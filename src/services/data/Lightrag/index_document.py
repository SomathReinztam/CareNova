"""Servicio de indexación: mete los chunks en LightRAG para construir el grafo.

Tercer paso del pipeline (después de que Processing dejó los DocumentChunk en
estado `pending`):

    DocumentChunk (index_status=pending)
      -> get_rag(workspace)                # una instancia de LightRAG por colección
      -> ainsert por lotes de los chunks   # entidades/relaciones + vectores
      -> guardar lightrag_chunk_id + lightrag_track_id, index_status=indexed

El aislamiento por padecimiento se logra con el `workspace` (== slug de la
colección), que en Neo4j es un label y en Postgres una columna: todo convive en
la misma base física (Neo4j Community) pero namespaced por colección.

Los chunks de cada documento se envían en UN solo `ainsert` (lista): LightRAG
los procesa en paralelo (max_parallel_insert / llm_model_max_async), en vez de
uno por uno. Lanzar varios `ainsert` a la vez, en cambio, chocaría con el lock
"pipeline busy" de LightRAG.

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
from .get_lightrag.vllm_googleEmb import (
    EMBED_MODEL_NAME,
    LLM_MODEL_NAME,
    embed_tracker,
    get_rag,
    llm_tracker,
)
from .lightrag_helper import insert_chunks_to_lightrag
from .reconcile_index_status import apply_status_from_lightrag

logger = get_logger(module_name="lightrag_index", DIR="Indexacion")


async def index_processed_document(
    session: AsyncSession,
    processed_document: cm.ProcessedDocument,
) -> tuple[int, int]:
    """Indexa en LightRAG los chunks `pending`/`failed` de un ProcessedDocument.

    Envía TODOS los chunks del documento en un solo `ainsert` por lotes: LightRAG
    los procesa en paralelo (según max_parallel_insert / llm_model_max_async),
    aprovechando el batching del server vLLM. Devuelve (indexados_ok, con_error).
    Re-ejecutar retoma los `pending`/`failed` (LightRAG deduplica por doc_id).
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

    # Snapshot de los trackers antes del lote. El bucle procesa un documento a la
    # vez, así que el delta antes/después es el consumo exacto de ESTE documento.
    llm_before = llm_tracker.get_usage()
    embed_before = embed_tracker.get_usage()

    contents = [c.content for c in chunks]
    chunk_ids = [str(c.id) for c in chunks]
    # file_path ÚNICO por chunk: LightRAG deduplica por basename del file_path,
    # así que repetir el mismo path colapsaría todos los chunks del documento a
    # uno solo (el resto quedarían como `dup-…`). El sufijo #cN los distingue.
    file_paths = [f"{file_path}#c{c.chunk_order_index}" for c in chunks]

    try:
        await insert_chunks_to_lightrag(rag, contents, chunk_ids, file_paths)
        # No marcar 'indexed' a ciegas: reflejar lo que LightRAG realmente procesó
        # (processed/failed/duplicado) leyendo lightrag_doc_status por chunk-{id}.
        counts = await apply_status_from_lightrag(session, chunks, workspace)
        for chunk in chunks:
            if chunk.index_status == cm.IndexStatus.indexed:
                chunk.error_msg = None

        # Contabilidad de tokens a nivel de documento (delta del lote). Acumula por
        # si se indexa en varias pasadas. Sirve igual para vLLM o Gemini.
        llm_after = llm_tracker.get_usage()
        embed_after = embed_tracker.get_usage()
        processed_document.index_model = LLM_MODEL_NAME
        processed_document.index_embed_model = EMBED_MODEL_NAME
        processed_document.index_input_tokens = (processed_document.index_input_tokens or 0) + (
            llm_after["prompt_tokens"] - llm_before["prompt_tokens"]
        )
        processed_document.index_output_tokens = (processed_document.index_output_tokens or 0) + (
            llm_after["completion_tokens"] - llm_before["completion_tokens"]
        )
        processed_document.index_embed_tokens = (processed_document.index_embed_tokens or 0) + (
            embed_after["total_tokens"] - embed_before["total_tokens"]
        )

        await session.commit()
        ok = counts.get(cm.IndexStatus.indexed.value, 0)
        fail = len(chunks) - ok
    except Exception as e:
        await session.rollback()
        for chunk in chunks:
            chunk.index_status = cm.IndexStatus.failed
            chunk.error_msg = str(e)[:2000]
        await session.commit()
        ok, fail = 0, len(chunks)
        logger.error(f"[{workspace}] falló lote de {len(chunks)} chunk(s): {e}")

    spent = llm_tracker.get_usage()["total_tokens"] - llm_before["total_tokens"]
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

        ws_result = await session.execute(
            select(cm.ProcessedDocument.lightrag_workspace)
            .where(
                cm.ProcessedDocument.id.in_(pd_ids),
                cm.ProcessedDocument.lightrag_workspace.isnot(None),
            )
            .distinct()
        )
        workspaces = list(ws_result.scalars().all())
    # La sesión anterior ya está cerrada aquí: NO hay transacción de la app abierta.

    # Precalienta LightRAG por workspace ANTES del bucle. initialize_storages hace
    # CREATE INDEX CONCURRENTLY sobre lightrag_doc_status, que espera a que
    # terminen TODAS las transacciones abiertas. Si lo llamáramos dentro del bucle
    # (con el session.get del documento abriendo transacción), se bloquearían
    # mutuamente para siempre. Aquí corre sin ninguna transacción de la app viva.
    logger.info(f"Inicializando LightRAG para {len(workspaces)} workspace(s)…")
    for ws in workspaces:
        await get_rag(ws)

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
