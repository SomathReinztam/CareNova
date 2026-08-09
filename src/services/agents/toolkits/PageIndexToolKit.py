"""Toolkit de navegación jerárquica sobre los documentos (PageIndex).

Da al agente una forma de explorar el corpus SIN embeddings, bajando de lo
general a lo concreto (igual que el comando `tree` de Linux):

    browse_collections()                      -> colecciones + su resumen
    browse_collections(["appendicitis"])      -> documentos de esa colección + resumen
    browse_document_tree("appendicitis","X")  -> árbol de secciones (node_id + resumen)
    read_nodes("appendicitis","X",["0003"])   -> texto crudo de esos nodos

Identificadores AMIGABLES (no UUIDs), estables y legibles para el LLM:
  - colección -> `slug`            (único; p. ej. "appendicitis")
  - documento -> `sanitized_name`  (único dentro de la colección)
  - nodo      -> `node_id`         (estable dentro del documento; p. ej. "0003")

Las tools son de solo lectura: cada una abre su propia sesión y no escribe nada.
Se apoyan en las tablas carenova_collections / carenova_source_documents /
carenova_processed_documents / carenova_document_tree_nodes y en los resúmenes
que generan los servicios de PageIndex.
"""

from __future__ import annotations

from typing import List, Optional

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db import carenova_models as cm
from src.db.session import AsyncSessionLocal

_NO_SUMMARY = "(sin resumen aún)"


class PageIndexToolKit:
    """Agrupa las tools de navegación jerárquica del corpus."""

    def __init__(self, session_factory=AsyncSessionLocal):
        # Inyectable para tests; por defecto la fábrica de sesiones de la app.
        self._session_factory = session_factory

    # ------------------------------------------------------------------ #
    # Resolutores de identificadores amigables -> filas de la DB.        #
    # ------------------------------------------------------------------ #

    async def _resolve_collection(
        self, session: AsyncSession, ref: str
    ) -> Optional[cm.Collection]:
        """slug (o nombre) -> Collection. Exacto por slug; si no, ilike slug/nombre."""
        ref = (ref or "").strip()
        coll = (
            await session.execute(select(cm.Collection).where(cm.Collection.slug == ref))
        ).scalar_one_or_none()
        if coll is not None:
            return coll
        return (
            await session.execute(
                select(cm.Collection)
                .where(or_(cm.Collection.slug.ilike(ref), cm.Collection.name.ilike(ref)))
                .limit(1)
            )
        ).scalar_one_or_none()

    async def _resolve_document(
        self, session: AsyncSession, collection_id, ref: str
    ) -> Optional[cm.SourceDocument]:
        """(colección, sanitized_name) -> SourceDocument. Exacto; si no, ilike."""
        ref = (ref or "").strip()
        base = select(cm.SourceDocument).where(
            cm.SourceDocument.collection_id == collection_id
        )
        doc = (
            await session.execute(base.where(cm.SourceDocument.sanitized_name == ref))
        ).scalar_one_or_none()
        if doc is not None:
            return doc
        return (
            await session.execute(
                base.where(
                    or_(
                        cm.SourceDocument.sanitized_name.ilike(f"%{ref}%"),
                        cm.SourceDocument.original_filename.ilike(f"%{ref}%"),
                    )
                ).limit(1)
            )
        ).scalar_one_or_none()

    async def _processed_for(
        self, session: AsyncSession, document_id
    ) -> Optional[cm.ProcessedDocument]:
        return (
            await session.execute(
                select(cm.ProcessedDocument).where(
                    cm.ProcessedDocument.document_id == document_id
                )
            )
        ).scalar_one_or_none()

    # ------------------------------------------------------------------ #
    # Tool 1: navegar colecciones <-> documentos.                        #
    # ------------------------------------------------------------------ #

    async def _browse_collections(self, collections: Optional[List[str]] = None) -> str:
        """Sin `collections`: lista las colecciones con su resumen.

        Con una lista de slugs: por cada colección, lista sus documentos con el
        resumen de cada uno.
        """
        async with self._session_factory() as session:
            # --- Modo 1: sin argumento -> catálogo de colecciones ---
            if not collections:
                rows = (
                    await session.execute(
                        select(
                            cm.Collection.slug,
                            cm.Collection.name,
                            cm.Collection.summary,
                        ).order_by(cm.Collection.slug)
                    )
                ).all()
                if not rows:
                    return "No hay colecciones registradas."
                lines = ["Colecciones disponibles:"]
                for slug, name, summary in rows:
                    lines.append(f"- {slug} ({name}) — {(summary or _NO_SUMMARY).strip()}")
                return "\n".join(lines)

            # --- Modo 2: con slugs -> documentos de cada colección ---
            out: List[str] = []
            for ref in collections:
                coll = await self._resolve_collection(session, ref)
                if coll is None:
                    out.append(f"Colección '{ref}': no encontrada.")
                    continue
                docs = (
                    await session.execute(
                        select(
                            cm.SourceDocument.sanitized_name,
                            cm.ProcessedDocument.summary,
                        )
                        .join(
                            cm.ProcessedDocument,
                            cm.ProcessedDocument.document_id == cm.SourceDocument.id,
                        )
                        .where(cm.SourceDocument.collection_id == coll.id)
                        .order_by(cm.SourceDocument.sanitized_name)
                    )
                ).all()
                header = f"Colección '{coll.slug}' ({coll.name}):"
                if not docs:
                    out.append(f"{header}\n  (sin documentos procesados)")
                    continue
                block = [header]
                for name, summary in docs:
                    block.append(f"- {name} — {(summary or _NO_SUMMARY).strip()}")
                out.append("\n".join(block))
            return "\n\n".join(out)

    # ------------------------------------------------------------------ #
    # Tool 2: árbol de un documento (node_id + resumen), estilo `tree`.  #
    # ------------------------------------------------------------------ #

    async def _browse_document_tree(self, collection: str, document: str) -> str:
        async with self._session_factory() as session:
            coll = await self._resolve_collection(session, collection)
            if coll is None:
                return f"Colección '{collection}': no encontrada."
            doc = await self._resolve_document(session, coll.id, document)
            if doc is None:
                return f"Documento '{document}' no encontrado en '{coll.slug}'."
            pd = await self._processed_for(session, doc.id)
            if pd is None:
                return f"El documento '{doc.sanitized_name}' aún no está procesado (sin árbol)."

            rows = (
                await session.execute(
                    select(
                        cm.DocumentTreeNode.node_id,
                        cm.DocumentTreeNode.title,
                        cm.DocumentTreeNode.summary,
                        cm.DocumentTreeNode.depth,
                    )
                    .where(cm.DocumentTreeNode.processed_document_id == pd.id)
                    .order_by(
                        cm.DocumentTreeNode.line_num.nulls_last(),
                        cm.DocumentTreeNode.depth,
                        cm.DocumentTreeNode.sibling_order,
                    )
                )
            ).all()
            if not rows:
                return f"El documento '{doc.sanitized_name}' no tiene nodos en el árbol."

            lines = [
                f"Árbol de '{doc.sanitized_name}' en '{coll.slug}' "
                f"(usa los node_id entre [] con read_nodes):"
            ]
            for node_id, title, summary, depth in rows:
                indent = "  " * max(depth or 0, 0)
                desc = (summary or _NO_SUMMARY).strip()
                lines.append(f"{indent}[{node_id}] {(title or '').strip()} — {desc}")
            return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Tool 3: leer el contenido crudo de nodos concretos.                #
    # ------------------------------------------------------------------ #

    async def _read_nodes(
        self, collection: str, document: str, node_ids: List[str]
    ) -> str:
        if not node_ids:
            return "Debes indicar al menos un node_id (obtenlos con browse_document_tree)."
        async with self._session_factory() as session:
            coll = await self._resolve_collection(session, collection)
            if coll is None:
                return f"Colección '{collection}': no encontrada."
            doc = await self._resolve_document(session, coll.id, document)
            if doc is None:
                return f"Documento '{document}' no encontrado en '{coll.slug}'."
            pd = await self._processed_for(session, doc.id)
            if pd is None:
                return f"El documento '{doc.sanitized_name}' aún no está procesado."

            wanted = [str(n).strip() for n in node_ids]
            rows = (
                await session.execute(
                    select(
                        cm.DocumentTreeNode.node_id,
                        cm.DocumentTreeNode.title,
                        cm.DocumentTreeNode.content,
                    ).where(
                        cm.DocumentTreeNode.processed_document_id == pd.id,
                        cm.DocumentTreeNode.node_id.in_(wanted),
                    )
                )
            ).all()
            found = {node_id: (title, content) for node_id, title, content in rows}

            blocks: List[str] = []
            for nid in wanted:  # respeta el orden pedido por el agente
                if nid not in found:
                    blocks.append(f"[{nid}] (no existe en este documento)")
                    continue
                title, content = found[nid]
                body = (content or "").strip() or "(nodo sin contenido)"
                blocks.append(f"[{nid}] {(title or '').strip()}\n{body}")
            return "\n\n".join(blocks)

    # ------------------------------------------------------------------ #
    # Esquemas de argumentos (Pydantic) y registro de tools.             #
    # ------------------------------------------------------------------ #

    class BrowseCollections(BaseModel):
        collections: Optional[List[str]] = Field(
            default=None,
            description=(
                "Slugs de colecciones a expandir. Si se omite, devuelve el catálogo "
                "de colecciones con su resumen. Si se pasa, devuelve los documentos "
                "(con resumen) de cada colección indicada."
            ),
        )

    class BrowseDocumentTree(BaseModel):
        collection: str = Field(description="Slug de la colección (p. ej. 'appendicitis').")
        document: str = Field(
            description="Nombre del documento (sanitized_name) dentro de la colección."
        )

    class ReadNodes(BaseModel):
        collection: str = Field(description="Slug de la colección.")
        document: str = Field(description="Nombre del documento (sanitized_name).")
        node_ids: List[str] = Field(
            description=(
                "Lista de node_id a leer (los que muestra browse_document_tree entre "
                "corchetes, p. ej. ['0003','0005'])."
            )
        )

    def get_tools(self) -> List[BaseTool]:
        return [
            StructuredTool.from_function(
                name="browse_collections",
                description=(
                    "Navega el corpus de arriba hacia abajo. Sin argumentos: lista las "
                    "colecciones (temas/padecimientos) con su resumen. Con una lista de "
                    "slugs: lista los documentos de esas colecciones con su resumen. "
                    "Empieza aquí para orientarte antes de entrar a un documento."
                ),
                coroutine=self._browse_collections,
                args_schema=self.BrowseCollections,
            ),
            StructuredTool.from_function(
                name="browse_document_tree",
                description=(
                    "Muestra el árbol de secciones de UN documento (estilo `tree`): "
                    "cada nodo con su node_id y su resumen, indentado por jerarquía. "
                    "Úsalo para ubicar qué secciones te interesan y luego leerlas con "
                    "read_nodes."
                ),
                coroutine=self._browse_document_tree,
                args_schema=self.BrowseDocumentTree,
            ),
            StructuredTool.from_function(
                name="read_nodes",
                description=(
                    "Devuelve el TEXTO CRUDO de nodos concretos de un documento, dados "
                    "sus node_id. Úsalo para profundizar solo en las secciones que te "
                    "interesan tras revisar browse_document_tree."
                ),
                coroutine=self._read_nodes,
                args_schema=self.ReadNodes,
            ),
        ]
