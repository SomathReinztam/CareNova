"""Servicio de indexación: mete los chunks en LightRAG para construir el grafo.

Tercer paso del pipeline (después de que Processing dejó los DocumentChunk en
estado `pending`):

    DocumentChunk (index_status=pending)
      -> get_rag(workspace)                # una instancia de LightRAG por colección
      -> por cada chunk: ainsert al grafo  # entidades/relaciones + vectores
      -> guardar lightrag_chunk_id + lightrag_track_id, index_status=indexed

El aislamiento por padecimiento se logra con el `workspace` (== slug de la
colección), que en Neo4j es un label y en Postgres una columna: todo convive en
la misma base física (Neo4j Community) pero namespaced por colección.

Los chunks se indexan de forma secuencial dentro de un documento: cada `ainsert`
dispara el pipeline completo de LightRAG (extracción con LLM), que ya es pesado.

Uso:
    python3 -m src.services.data.Lightrag.index_document   # indexa todos los pending
"""

from __future__ import annotations

import asyncio

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db import carenova_models as cm
from src.db.session import AsyncSessionLocal
from src.logging_config import get_logger
from .get_lightrag.gemini_googleEmb import get_rag, llm_tracker
from .lightrag_helper import insert_chunk_to_lightrag

logger = get_logger(module_name="lightrag_index", DIR="Indexacion")


async def index_processed_document(
    session: AsyncSession,
    processed_document: cm.ProcessedDocument,
) -> tuple[int, int]:
    """Indexa en LightRAG todos los chunks `pending` de un ProcessedDocument.

    Devuelve (indexados_ok, con_error). Cada chunk se confirma por separado, así
    que un fallo aislado no pierde el progreso de los demás; re-ejecutar retoma
    los que quedaron `pending`/`failed` (LightRAG deduplica por doc_id).
    """
    workspace = processed_document.lightrag_workspace
    if not workspace:
        raise ValueError(
            f"ProcessedDocument {processed_document.id} sin lightrag_workspace; "
            "no se puede indexar."
        )

    rag = await get_rag(workspace)
    file_path = processed_document.md_minio_object_key

    result = await session.execute(
        select(cm.DocumentChunk)
        .where(
            cm.DocumentChunk.processed_document_id == processed_document.id,
            cm.DocumentChunk.index_status.in_(
                [cm.IndexStatus.pending, cm.IndexStatus.failed]
            ),
        )
        .order_by(cm.DocumentChunk.chunk_order_index)
    )
    chunks = list(result.scalars().all())
    if not chunks:
        return 0, 0

    tokens_before = llm_tracker.get_usage()["total_tokens"]
    ok = fail = 0

    for chunk in chunks:
        try:
            doc_id, track_id = await insert_chunk_to_lightrag(
                rag, chunk.content, str(chunk.id), file_path=file_path
            )
            chunk.lightrag_chunk_id = doc_id
            chunk.lightrag_track_id = track_id
            chunk.index_status = cm.IndexStatus.indexed
            chunk.error_msg = None
            await session.commit()
            ok += 1
        except Exception as e:
            await session.rollback()
            chunk.index_status = cm.IndexStatus.failed
            chunk.error_msg = str(e)[:2000]
            await session.commit()
            fail += 1
            logger.error(f"[{workspace}] falló chunk #{chunk.chunk_order_index}: {e}")

    spent = llm_tracker.get_usage()["total_tokens"] - tokens_before
    logger.info(
        f"[{workspace}] doc {processed_document.id}: "
        f"{ok} chunk(s) indexado(s), {fail} con error, ~{spent} tokens LLM."
    )
    return ok, fail


async def index_all_pending() -> None:
    """Indexa los chunks pendientes de todos los ProcessedDocument, doc por doc."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(cm.DocumentChunk.processed_document_id)
            .where(
                cm.DocumentChunk.index_status.in_(
                    [cm.IndexStatus.pending, cm.IndexStatus.failed]
                )
            )
            .distinct()
        )
        pd_ids = list(result.scalars().all())

    logger.info(f"{len(pd_ids)} documento(s) con chunks por indexar.")
    total_ok = total_fail = 0
    for pd_id in pd_ids:
        async with AsyncSessionLocal() as session:
            pd = await session.get(cm.ProcessedDocument, pd_id)
            if pd is None:
                continue
            ok, fail = await index_processed_document(session, pd)
            total_ok += ok
            total_fail += fail

    logger.info(f"Indexación terminada: {total_ok} chunk(s) ok, {total_fail} con error.")


if __name__ == "__main__":
    asyncio.run(index_all_pending())
