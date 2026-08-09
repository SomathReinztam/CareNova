"""Servicio de extracción: convierte un PDF a Markdown y lo guarda.

Segundo paso del pipeline (después de que MinIO tiene el PDF y su SourceDocument):

    SourceDocument (status=uploaded)
      -> descargar PDF de MinIO a un directorio temporal
      -> PdfInspector.inspect_pdf   (needs_ocr / page_count / pdf_type)
      -> needs_ocr ? Mineru(cloud) : PdfInspector.convert_pdf   (solo texto -> .md)
      -> subir .md a MinIO + crear ProcessedDocument (status del doc: processed)

NO chunkea: eso lo hace el comando aparte `chunk_document`. Tampoco resume el
.md ni indexa en LightRAG.

PdfInspector y Mineru son síncronos (y Mineru hace I/O de red), así que se
ejecutan en un hilo con asyncio.to_thread para no bloquear el event loop.

Al procesar el lote pendiente, los documentos van en paralelo con concurrencia
acotada (asyncio.gather + Semaphore), así un OCR lento de Mineru no bloquea al
resto de la cola.

Uso:
    python3 -m src.services.data.Processing.process_document   # procesa los 'uploaded'
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from sqlalchemy import select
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


async def process_document(
    session: AsyncSession,
    source_document: cm.SourceDocument,
    *,
    force: bool = False,
) -> cm.ProcessedDocument:
    """Extrae el texto de un SourceDocument y sube el .md creando el ProcessedDocument.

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
            # Nombre local = UUID del doc (corto): algunos nombres saneados son tan
            # largos que, con el sufijo temporal que añade MinIO al descargar,
            # superan el límite de 255 bytes del sistema de archivos (ENAMETOOLONG).
            # El nombre "bonito" del .md se conserva en el object_key de MinIO.
            pdf_local = tmp / f"{source_document.id}.pdf"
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

            source_document.status = cm.DocumentStatus.processed
            source_document.error_msg = None
            await session.commit()
            logger.info(f"[{slug}] '{source_document.sanitized_name}' -> {engine.value} (extraído).")
            return pd

    except Exception as e:
        await session.rollback()
        source_document.status = cm.DocumentStatus.failed
        source_document.error_msg = str(e)[:2000]
        await session.commit()
        logger.error(f"[{slug}] falló '{source_document.sanitized_name}': {e}")
        raise


async def _process_one(doc_id, semaphore: asyncio.Semaphore) -> bool:
    """Procesa un solo documento en su PROPIA sesión. Devuelve True si tuvo éxito.

    Cada tarea abre su propia sesión: en SQLAlchemy async una sesión no se puede
    compartir entre corutinas concurrentes. El semáforo envuelve TODO el trabajo
    (sesión + conversión), así que hay como máximo `PROCESS_CONCURRENCY` sesiones
    abiertas a la vez y no se agota el pool de conexiones (QueuePool).
    """
    async with semaphore:
        async with AsyncSessionLocal() as session:
            doc = await session.get(cm.SourceDocument, doc_id)
            try:
                await process_document(session, doc)
                return True
            except Exception:
                return False  # ya se logueó dentro de process_document


async def process_all_pending() -> None:
    """Extrae los SourceDocument pendientes (`uploaded`) y reintenta los `failed`.

    Los documentos se procesan en paralelo con concurrencia acotada: un PDF que
    necesita OCR (Mineru cloud, lento) ya no bloquea la cola, y los de solo texto
    (PdfInspector, rápido) avanzan mientras aquel espera la respuesta de la API.
    """
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(cm.SourceDocument.id).where(
                cm.SourceDocument.status.in_(
                    [cm.DocumentStatus.uploaded, cm.DocumentStatus.failed]
                )
            )
        )
        doc_ids = list(result.scalars().all())

    logger.info(
        f"{len(doc_ids)} documento(s) por procesar "
        f"(concurrencia={conf.PROCESS_CONCURRENCY})."
    )
    if not doc_ids:
        return

    semaphore = asyncio.Semaphore(conf.PROCESS_CONCURRENCY)
    results = await asyncio.gather(*(_process_one(d, semaphore) for d in doc_ids))

    ok = sum(results)
    fail = len(results) - ok
    logger.info(f"Extracción terminada: {ok} ok, {fail} con error.")


if __name__ == "__main__":
    asyncio.run(process_all_pending())
