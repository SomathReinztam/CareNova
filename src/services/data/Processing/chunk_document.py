"""Servicio de chunking: parte el .md ya procesado en DocumentChunk.

Tercer paso del pipeline (después de `process_document`, que dejó el .md en MinIO
y creó el ProcessedDocument):

    ProcessedDocument (con .md en MinIO)
      -> descargar el .md de MinIO
      -> chunkear (RecursiveCharacterTextSplitter, separadores por párrafo)
      -> crear DocumentChunk[] (index_status=pending, listos para LightRAG)

Selecciona los ProcessedDocument que aún NO tienen chunks (no hace falta un
estado nuevo: "sin chunks" == "sin chunkear"). Con --force / force=True re-chunkea
borrando los chunks previos.

Uso:
    python3 -m src.services.data.Processing.chunk_document   # chunkea lo que falte
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import delete, exists, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db import carenova_models as cm
from src.db.session import AsyncSessionLocal
from src.logging_config import get_logger
from . import conf
from ..Minio.store_pdf import download_text

logger = get_logger(module_name="doc_chunking", DIR="Procesamiento")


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


async def chunk_processed_document(
    session: AsyncSession,
    processed_document: cm.ProcessedDocument,
    *,
    force: bool = False,
) -> int:
    """Descarga el .md del ProcessedDocument y crea sus DocumentChunk.

    Devuelve el número de chunks creados. Controla su propia transacción.
    """
    pd = processed_document

    if force:
        await session.execute(
            delete(cm.DocumentChunk).where(cm.DocumentChunk.processed_document_id == pd.id)
        )
        await session.flush()

    md_text = await download_text(pd.md_minio_object_key, bucket=pd.md_minio_bucket)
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
    await session.commit()

    key = Path(pd.md_minio_object_key)
    logger.info(f"[{key.parent}] '{key.name}' -> {len(chunks)} chunk(s).")
    return len(chunks)


async def chunk_all_pending(*, force: bool = False) -> None:
    """Chunkea los ProcessedDocument que aún no tienen chunks (o todos si force)."""
    async with AsyncSessionLocal() as session:
        stmt = select(cm.ProcessedDocument.id)
        if not force:
            # Solo los que NO tienen ningún DocumentChunk todavía.
            has_chunks = exists().where(
                cm.DocumentChunk.processed_document_id == cm.ProcessedDocument.id
            )
            stmt = stmt.where(~has_chunks)
        result = await session.execute(stmt)
        pd_ids = list(result.scalars().all())

    logger.info(f"{len(pd_ids)} documento(s) por chunkear.")
    ok = fail = total_chunks = 0
    for pd_id in pd_ids:
        async with AsyncSessionLocal() as session:
            pd = await session.get(cm.ProcessedDocument, pd_id)
            if pd is None:
                continue
            try:
                total_chunks += await chunk_processed_document(session, pd, force=force)
                ok += 1
            except Exception as e:
                await session.rollback()
                fail += 1
                logger.error(f"falló chunking de ProcessedDocument {pd_id}: {e}")

    logger.info(f"Chunking terminado: {ok} doc(s) ok, {fail} con error, {total_chunks} chunk(s).")


if __name__ == "__main__":
    asyncio.run(chunk_all_pending())
