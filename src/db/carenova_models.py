"""Modelos propios de CareNova (aplicación).

Separados de `lightrag_models.py`, que refleja el esquema que LightRAG crea por
su cuenta. Aquí modelamos el ciclo de vida de un documento que sube el usuario:

    upload (MinIO)            -> Document
      -> PdfInspector / Mineru -> ProcessedDocument (.md + resumen)
        -> chunking            -> DocumentChunk (uno por chunk)
          -> LightRAG          -> se puebla el grafo (tablas lightrag_*)

Los campos `lightrag_*` son *puentes* hacia las tablas de LightRAG. No hay FK a
nivel de base de datos (LightRAG gestiona su propio esquema y usa claves
compuestas workspace+id), pero guardar estos identificadores permite ir del
grafo de conocimiento de vuelta al documento/chunk de origen y viceversa.
"""

from __future__ import annotations

import enum

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Enum,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    JSON,
    Float,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, relationship


class CareNovaBase(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Enumeraciones (guardadas como VARCHAR + CHECK, no como tipos ENUM nativos de
# PG, para no complicar migraciones durante el hackatón: native_enum=False).
# ---------------------------------------------------------------------------


class FileType(str, enum.Enum):
    """Tipo de archivo subido. Por ahora todo es PDF, pero dejamos el enum listo."""

    pdf = "pdf"
    xlsx = "xlsx"
    video = "video"
    image = "image"
    other = "other"


class DocumentStatus(str, enum.Enum):
    """Estado del documento crudo dentro del pipeline."""

    uploaded = "uploaded"          # ya está en MinIO, sin procesar
    inspecting = "inspecting"      # PdfInspector clasificándolo
    processing = "processing"      # convirtiéndose a Markdown (Inspector o Mineru)
    processed = "processed"        # .md generado -> existe un ProcessedDocument
    failed = "failed"


class ProcessingEngine(str, enum.Enum):
    """Motor que convirtió el documento a Markdown."""

    pdf_inspector = "pdf_inspector"   # PDF de texto nativo
    mineru = "mineru"                 # requería OCR


class IndexStatus(str, enum.Enum):
    """Estado de indexación en LightRAG (aplica a ProcessedDocument y a chunks)."""

    pending = "pending"       # aún no enviado a LightRAG
    indexing = "indexing"     # en curso
    indexed = "indexed"       # incorporado al grafo
    failed = "failed"


# Helpers para no repetir la configuración del Enum en cada columna.
def _enum(py_enum, name):
    return Enum(py_enum, name=name, native_enum=False, validate_strings=True)


_UUID_PK = Column(
    UUID(as_uuid=True),
    primary_key=True,
    server_default=text("gen_random_uuid()"),  # PG16 lo trae de fábrica
)


# ---------------------------------------------------------------------------
# 0) Colección / padecimiento. Cada colección == un `workspace` de LightRAG.
#    El `slug` (saneado) es la fuente de verdad: nombre de carpeta en MinIO,
#    workspace del grafo y prefijo de los object_key.
# ---------------------------------------------------------------------------


class Collection(CareNovaBase):
    __tablename__ = "carenova_collections"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )

    # slug saneado y ÚNICO: 'colorectal_cancer', 'breast_cancer', ...
    # Se usa tal cual como workspace en LightRAG y como carpeta en MinIO.
    slug = Column(String(255), nullable=False, unique=True, index=True)
    # Nombre legible para mostrar en el frontend: 'Colorectal Cancer'.
    name = Column(String(255), nullable=False)
    # `description` la escribe el USUARIO; `summary` lo genera el LLM haciendo
    # rollup de los resúmenes de los documentos de la colección (son cosas
    # distintas). Mismo patrón que DocumentTreeNode/ProcessedDocument.summary:
    #   summary IS NULL           -> pendiente o falló (ver summary_error)
    #   summary_error IS NOT NULL -> último intento falló, con el motivo
    description = Column(Text)
    summary = Column(Text)
    summary_model = Column(String(128))              # qué modelo lo generó
    summary_input_tokens = Column(Integer)           # tokens de entrada gastados
    summary_output_tokens = Column(Integer)          # tokens de salida gastados
    summary_error = Column(Text)                     # motivo de la última falla

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    documents = relationship(
        "SourceDocument",
        back_populates="collection",
        cascade="all, delete-orphan",
    )


# ---------------------------------------------------------------------------
# 1) Documento crudo tal como lo sube el usuario (vive en MinIO).
# ---------------------------------------------------------------------------


class SourceDocument(CareNovaBase):
    __tablename__ = "carenova_source_documents"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )

    # A qué padecimiento pertenece. Obligatorio: el frontend fuerza al usuario a
    # elegir una colección existente o crear una nueva antes de subir.
    collection_id = Column(
        UUID(as_uuid=True),
        ForeignKey("carenova_collections.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    file_type = Column(
        _enum(FileType, "carenova_file_type"),
        nullable=False,
        default=FileType.pdf,
        server_default=FileType.pdf.value,
    )

    # Identidad en MinIO. Guardamos bucket + object key (NO una URL prefirmada,
    # que expira). La URL de descarga se genera al vuelo cuando se necesite.
    minio_bucket = Column(String(255), nullable=False)
    minio_object_key = Column(String(1024), nullable=False)

    original_filename = Column(String(1024), nullable=False)
    # Nombre saneado (sanitize_name): usable como carpeta/stem y en object_key.
    sanitized_name = Column(String(1024), nullable=False, index=True)
    # mime_type = Column(String(128))                 # p. ej. application/pdf
    size_bytes = Column(BigInteger, nullable=False)
    checksum_sha256 = Column(String(64), index=True)  # dedupe / integridad

    status = Column(
        _enum(DocumentStatus, "carenova_document_status"),
        nullable=False,
        default=DocumentStatus.uploaded,
        server_default=DocumentStatus.uploaded.value,
        index=True,
    )

    # Metadatos que devuelve PdfInspector.inspect_pdf() al clasificar.
    needs_ocr = Column(Boolean)          # None hasta que se inspecciona
    page_count = Column(Integer)
    pdf_type = Column(String(64))        # 'text_based', etc.

    error_msg = Column(Text)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    collection = relationship("Collection", back_populates="documents")
    processed = relationship(
        "ProcessedDocument",
        back_populates="document",
        cascade="all, delete-orphan",
        uselist=False,  # un documento -> un .md (one-to-one)
    )

    __table_args__ = (
        UniqueConstraint("minio_bucket", "minio_object_key", name="uq_document_minio_object"),
        # Evita subir el mismo documento dos veces al mismo padecimiento.
        UniqueConstraint("collection_id", "sanitized_name", name="uq_document_name_per_collection"),
    )


# ---------------------------------------------------------------------------
# 2) Documento ya convertido a Markdown (por PdfInspector o Mineru) + resumen.
# ---------------------------------------------------------------------------


class ProcessedDocument(CareNovaBase):
    __tablename__ = "carenova_processed_documents"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )

    document_id = Column(
        UUID(as_uuid=True),
        ForeignKey("carenova_source_documents.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,   # one-to-one; quítalo si un doc puede reprocesarse a varios .md
        index=True,
    )

    engine = Column(_enum(ProcessingEngine, "carenova_processing_engine"), nullable=False)

    # El .md resultante, también guardado en MinIO.
    md_minio_bucket = Column(String(255), nullable=False)
    md_minio_object_key = Column(String(1024), nullable=False)

    # Resumen del documento (rollup de los resúmenes de sus DocumentTreeNode).
    # Lo genera un script aparte (PageIndex/summarize_documents.py), NO el
    # chunking ni build_tree. Mismo patrón que DocumentTreeNode.summary:
    #   summary IS NULL           -> pendiente o falló (ver summary_error)
    #   summary_error IS NOT NULL -> último intento falló, con el motivo
    summary = Column(Text)
    summary_model = Column(String(128))              # qué modelo lo generó
    summary_input_tokens = Column(Integer)           # tokens de entrada gastados
    summary_output_tokens = Column(Integer)          # tokens de salida gastados
    summary_error = Column(Text)                     # motivo de la última falla

    # # Estado de indexación: 'indexed' cuando TODOS sus chunks entraron a LightRAG.
    # index_status = Column(
    #     _enum(IndexStatus, "carenova_index_status"),
    #     nullable=False,
    #     default=IndexStatus.pending,
    #     server_default=IndexStatus.pending.value,
    #     index=True,
    # )
    # chunks_count = Column(Integer)   # total de chunks esperados

    # Workspace de LightRAG (== slug de la colección). Se guarda a nivel de
    # documento para saber en qué grafo/namespace viven sus chunks. La referencia
    # concreta a LightRAG (chunk_id / track_id) vive en DocumentChunk.
    lightrag_workspace = Column(String(255), index=True)

    # Contabilidad de la indexación en LightRAG (total del documento; sirve tanto
    # para vLLM como para Gemini). Se mide como delta del TokenTracker antes/después
    # del ainsert por lote, así que es exacto a nivel de documento.
    index_model = Column(String(128))          # LLM del grafo (gemma-4-26b / gemini-...)
    index_input_tokens = Column(Integer)       # tokens de entrada (prompt) del LLM
    index_output_tokens = Column(Integer)      # tokens de salida (completion) del LLM
    index_embed_model = Column(String(128))    # modelo de embeddings
    index_embed_tokens = Column(Integer)       # tokens de embeddings (aprox, tiktoken)

    error_msg = Column(Text)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    document = relationship("SourceDocument", back_populates="processed")
    chunks = relationship(
        "DocumentChunk",
        back_populates="processed_document",
        cascade="all, delete-orphan",
        order_by="DocumentChunk.chunk_order_index",
    )
    # Árbol semántico del documento (PageIndex). Hermano de `chunks`: mientras
    # los chunks alimentan el grafo de LightRAG, el árbol sirve para que un
    # agente navegue el documento capítulo->sección->subsección.
    tree_nodes = relationship(
        "DocumentTreeNode",
        back_populates="processed_document",
        cascade="all, delete-orphan",
    )


# ---------------------------------------------------------------------------
# 3) Chunks del documento procesado, con su estado en LightRAG.
# ---------------------------------------------------------------------------


class DocumentChunk(CareNovaBase):
    __tablename__ = "carenova_document_chunks"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )

    processed_document_id = Column(
        UUID(as_uuid=True),
        ForeignKey("carenova_processed_documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    content = Column(Text, nullable=False)
    chunk_order_index = Column(Integer, nullable=False)  # 0 = primer chunk
    tokens = Column(Integer)                             # opcional, útil para métricas

    index_status = Column(
        _enum(IndexStatus, "carenova_index_status"),
        nullable=False,
        default=IndexStatus.pending,
        server_default=IndexStatus.pending.value,
        index=True,
    )

    # Puente hacia lightrag_doc_chunks.id (el id del chunk dentro de LightRAG).
    lightrag_chunk_id = Column(String(255), index=True)
    lightrag_track_id = Column(String(255), index=True)

    error_msg = Column(Text)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    processed_document = relationship("ProcessedDocument", back_populates="chunks")

    __table_args__ = (
        UniqueConstraint(
            "processed_document_id",
            "chunk_order_index",
            name="uq_chunk_order_per_doc",
        ),
    )


# ---------------------------------------------------------------------------
# 4) Árbol semántico del documento (PageIndex).
#
#    PageIndex convierte el .md en un árbol tipo tabla-de-contenidos: cada nodo
#    es un capítulo / sección / subsección. Lo aplanamos a una tabla con
#    "adjacency list": cada fila guarda `parent_id` -> otra fila de ESTA misma
#    tabla (NULL = raíz del documento). Para recorrer un subárbol completo en
#    Postgres se usa `WITH RECURSIVE` sobre parent_id.
# ---------------------------------------------------------------------------


class DocumentTreeNode(CareNovaBase):
    __tablename__ = "carenova_document_tree_nodes"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )

    processed_document_id = Column(
        UUID(as_uuid=True),
        ForeignKey("carenova_processed_documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Nodo padre EN LA MISMA TABLA. NULL == raíz del documento.
    parent_id = Column(
        UUID(as_uuid=True),
        ForeignKey("carenova_document_tree_nodes.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )

    # Identificador que asigna PageIndex, estable dentro del documento ("0003").
    node_id = Column(String(16), nullable=False)

    title = Column(Text, nullable=False)         # encabezado de la sección
    content = Column(Text)                        # texto crudo de la sección (fuente del resumen)

    # --- Resumen del nodo -------------------------------------------------
    # Lo genera un script aparte (summarize_nodes.py), NO build_tree. Así el
    # resumen se puede reintentar por-nodo sin reconstruir el árbol.
    #   summary IS NULL          -> pendiente o falló (ver summary_error)
    #   summary_error IS NOT NULL -> último intento falló, con el motivo
    summary = Column(Text)
    summary_model = Column(String(128))          # modelo que generó el resumen
    summary_input_tokens = Column(Integer)       # tokens de entrada gastados
    summary_output_tokens = Column(Integer)      # tokens de salida gastados
    summary_error = Column(Text)                  # motivo de la última falla

    # Posición dentro del .md (PageIndex sobre markdown expone `line_num`).
    line_num = Column(Integer)
    # Reservados para cuando el árbol se construya desde el PDF (start/end page).
    start_page = Column(Integer)
    end_page = Column(Integer)

    depth = Column(Integer, nullable=False, default=0)          # 0 = raíz
    sibling_order = Column(Integer, nullable=False, default=0)  # orden entre hermanos

    created_at = Column(DateTime(timezone=True), server_default=func.now())

    processed_document = relationship("ProcessedDocument", back_populates="tree_nodes")
    # Relación auto-referencial: parent <-> children.
    parent = relationship(
        "DocumentTreeNode",
        remote_side=[id],
        back_populates="children",
    )
    children = relationship(
        "DocumentTreeNode",
        back_populates="parent",
        cascade="all, delete-orphan",
        order_by="DocumentTreeNode.sibling_order",
    )

    __table_args__ = (
        UniqueConstraint(
            "processed_document_id",
            "node_id",
            name="uq_tree_node_per_doc",
        ),
    )






# ==============================



class UserType(enum.Enum):
    USER = "user"  # Los usuarios humanos de CareNova
    MAINAGENT = "main_agent" # agente principal que puede invocar sub agentes, los mensajes de este agente principal con los subagentes tambien se guardaran en messages


class CareNovaUsers(CareNovaBase):
    __tablename__ = "carenova_users"

    id = Column(Integer, primary_key=True)
    email = Column(String(255))
    user_name = Column(String(255))
    user_type = Column(Enum(UserType))
    create_at = Column(DateTime, server_default=func.now())






class CareNovaChats(CareNovaBase):
    __tablename__ = "carenova_chats"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("carenova_users.id"))
    create_at = Column(DateTime, server_default=func.now())







class MessageRole(enum.Enum):
    SYSTEM = "System"
    HUMAN = "Human"
    AI = "Ai"
    TOOL = "Tool"

class CareNovaMessages(CareNovaBase):
    __tablename__ = "carenova_messages"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("carenova_users.id"))
    chat_id = Column(Integer, ForeignKey("carenova_chats.id"))
    role = Column(Enum(MessageRole), nullable=False)
    message = Column(JSON)
    model_name = Column(String(255), nullable=True)
    create_at = Column(DateTime, server_default=func.now())





class CareNovaStates(CareNovaBase):
    __tablename__ = "carenova_states"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("carenova_users.id"))
    chat_id = Column(Integer, ForeignKey("carenova_chats.id"))
    skills = Column(JSON, nullable=True)




class CareNovaChatModel(CareNovaBase):
    __tablename__ = "carenova_chatmodel"

    id = Column(Integer, primary_key=True)
    chat_id = Column(Integer, ForeignKey("carenova_chats.id"))
    model_name = Column(String(255))
    model_pricing = Column(Float)
    create_at = Column(DateTime, server_default=func.now())




