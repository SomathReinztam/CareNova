"""Servicio de procesamiento: extrae el texto de un PDF y lo chunkea.

Segundo paso del pipeline (después de que MinIO tiene el PDF y su SourceDocument):

    SourceDocument (status=uploaded)
      -> descargar PDF de MinIO a un directorio temporal
      -> PdfInspector.inspect_pdf   (needs_ocr / page_count / pdf_type)
      -> needs_ocr ? Mineru(cloud) : PdfInspector.convert_pdf   (solo texto -> .md)
      -> subir .md a MinIO + crear ProcessedDocument
      -> chunkear el .md (RecursiveCharacterTextSplitter, markdown)
      -> crear DocumentChunk[] (status=pending)

NO resume el .md ni indexa en LightRAG: eso queda para el siguiente paso.

PdfInspector y Mineru son síncronos (y Mineru hace I/O de red), así que se
ejecutan en un hilo con asyncio.to_thread para no bloquear el event loop.

Uso:
    python3 -m src.services.data.Processing.process_document        # todos los 'uploaded'
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import delete, select

from sqlalchemy.ext.asyncio import AsyncSession

from src.db import carenova_models as cm
from src.db.session import AsyncSessionLocal
from src.logging_config import get_logger
from . import conf
from ..Mineru.convert_pdf_cloud import convert_pdf_cloud
from ..Minio.store_pdf import download_to_path, store_markdown
from ..PdfInspector.convert_pdf import convert_pdf as inspector_convert
from ..PdfInspector.convert_pdf import inspect_pdf

logger = get_logger(module_name="doc_processing", DIR="Procesamiento")


def chunk_markdown(text: str) -> list[str]:
    """Parte un markdown en chunks para graph-RAG usando partición recursiva.

    Mide en caracteres; con ~4 chars/token, CHUNK_SIZE_CHARS/CHUNK_OVERLAP_CHARS
    equivalen a ~2500 tokens con 15% de solapamiento.
    """
    # Separadores por párrafo (no from_language(MARKDOWN)): partir en cada
    # encabezado '#' deja títulos aislados como chunks minúsculos. Con estos
    # separadores el encabezado queda pegado al inicio de su sección.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=conf.CHUNK_SIZE_CHARS,
        chunk_overlap=conf.CHUNK_OVERLAP_CHARS,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [c for c in splitter.split_text(text) if c.strip()]


async def process_document(
    session: AsyncSession,
    source_document: cm.SourceDocument,
    *,
    force: bool = False,
) -> cm.ProcessedDocument:
    """Procesa un SourceDocument: extrae texto, sube el .md y crea los chunks.

    Controla su propia transacción: hace commit al terminar y, ante un error,
    marca el documento como `failed` con el mensaje y re-lanza la excepción.
    """
    if source_document.status == cm.DocumentStatus.processed and not force:
        logger.info(f"'{source_document.sanitized_name}' ya procesado; se omite (force=False).")
        result = await session.execute(
            select(cm.ProcessedDocument).where(
                cm.ProcessedDocument.document_id == source_document.id
            )
        )
        return result.scalar_one_or_none()

    # El slug (workspace de la colección) es el prefijo del object_key.
    slug = source_document.minio_object_key.split("/", 1)[0]

    try:
        with tempfile.TemporaryDirectory(prefix="carenova_proc_") as tmp:
            tmp = Path(tmp)
            pdf_local = tmp / Path(source_document.minio_object_key).name
            await download_to_path(source_document.minio_object_key, pdf_local)

            # 1) Clasificar el PDF.
            source_document.status = cm.DocumentStatus.inspecting
            await session.flush()
            info = await asyncio.to_thread(inspect_pdf, pdf_local)
            source_document.needs_ocr = info["needs_ocr"]
            source_document.page_count = info["page_count"]
            source_document.pdf_type = info["pdf_type"]

            # 2) Convertir a Markdown por el motor adecuado.
            source_document.status = cm.DocumentStatus.processing
            await session.flush()
            out_dir = tmp / "out"
            if source_document.needs_ocr:
                engine = cm.ProcessingEngine.mineru
                md_path = await asyncio.to_thread(convert_pdf_cloud, pdf_local, out_dir)
            else:
                engine = cm.ProcessingEngine.pdf_inspector
                md_path = await asyncio.to_thread(inspector_convert, pdf_local, out_dir)
            md_text = Path(md_path).read_text(encoding="utf-8")

            # 3) Guardar el .md en MinIO + ProcessedDocument.
            pd = await store_markdown(session, source_document, md_text, engine, workspace=slug)

            # 4) Chunkear y persistir los chunks (pending para LightRAG).
            if force:
                await session.execute(
                    delete(cm.DocumentChunk).where(
                        cm.DocumentChunk.processed_document_id == pd.id
                    )
                )
            chunks = chunk_markdown(md_text)
            for i, ch in enumerate(chunks):
                session.add(
                    cm.DocumentChunk(
                        processed_document_id=pd.id,
                        content=ch,
                        chunk_order_index=i,
                        tokens=len(ch) // conf.CHARS_PER_TOKEN,
                        index_status=cm.IndexStatus.pending,
                    )
                )

            source_document.status = cm.DocumentStatus.processed
            source_document.error_msg = None
            await session.commit()
            logger.info(
                f"[{slug}] '{source_document.sanitized_name}' -> {engine.value}, "
                f"{len(chunks)} chunk(s)."
            )
            return pd

    except Exception as e:
        await session.rollback()
        source_document.status = cm.DocumentStatus.failed
        source_document.error_msg = str(e)[:2000]
        await session.commit()
        logger.error(f"[{slug}] falló '{source_document.sanitized_name}': {e}")
        raise


async def process_all_pending() -> None:
    """Procesa todos los SourceDocument en estado `uploaded`, uno por sesión."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(cm.SourceDocument.id).where(
                cm.SourceDocument.status == cm.DocumentStatus.uploaded
            )
        )
        doc_ids = list(result.scalars().all())

    logger.info(f"{len(doc_ids)} documento(s) por procesar.")
    ok = fail = 0
    for doc_id in doc_ids:
        async with AsyncSessionLocal() as session:
            doc = await session.get(cm.SourceDocument, doc_id)
            try:
                await process_document(session, doc)
                ok += 1
            except Exception:
                fail += 1  # ya se logueó dentro de process_document

    logger.info(f"Procesamiento terminado: {ok} ok, {fail} con error.")


if __name__ == "__main__":
    asyncio.run(process_all_pending())
