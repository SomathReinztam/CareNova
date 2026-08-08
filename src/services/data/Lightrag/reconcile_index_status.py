"""Reconcilia carenova_document_chunks.index_status con la verdad de LightRAG.

El `index_status` de nuestros chunks puede quedar desalineado con lo que LightRAG
realmente procesó (p. ej. si un chunk fue marcado `indexed` a ciegas pero LightRAG
lo dejó como duplicado). Este servicio consulta `lightrag_doc_status` por el id
determinista `chunk-{chunk_id}` y corrige el estado:

    LightRAG 'processed' -> indexed
    LightRAG 'failed'    -> failed
    'pending'/'processing' -> indexing
    sin fila (no llegó al grafo / deduplicado) -> pending  (para re-indexar)

No necesita instancia de LightRAG ni el servidor vLLM: es solo lectura/escritura
en Postgres.

Uso:
    python3 -m src.services.data.Lightrag.reconcile_index_status
"""

from __future__ import annotations

import asyncio

from lightrag.base import DocStatus
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db import carenova_models as cm
from src.db import lightrag_models as lm
from src.db.session import AsyncSessionLocal
from src.logging_config import get_logger

logger = get_logger(module_name="lightrag_reconcile", DIR="Indexacion")


def _map_status(lr_status: str | None) -> cm.IndexStatus:
    if lr_status == DocStatus.PROCESSED.value:
        return cm.IndexStatus.indexed
    if lr_status == DocStatus.FAILED.value:
        return cm.IndexStatus.failed
    # pending / processing en LightRAG
    return cm.IndexStatus.indexing


async def apply_status_from_lightrag(
    session: AsyncSession,
    chunks: list[cm.DocumentChunk],
    workspace: str,
) -> dict[str, int]:
    """Fija el index_status de `chunks` según lightrag_doc_status (por chunk-{id}).

    Reutilizable: lo usa tanto este servicio como index_document tras un ainsert.
    No hace commit (lo controla el caller). Devuelve conteos por estado.
    """
    if not chunks:
        return {}

    doc_ids = [f"chunk-{c.id}" for c in chunks]
    result = await session.execute(
        select(
            lm.LightRagDocStatus.id,
            lm.LightRagDocStatus.status,
            lm.LightRagDocStatus.track_id,
        ).where(
            lm.LightRagDocStatus.workspace == workspace,
            lm.LightRagDocStatus.id.in_(doc_ids),
        )
    )
    status_map = {rid: (status, track_id) for rid, status, track_id in result.all()}

    counts: dict[str, int] = {}
    for chunk in chunks:
        doc_id = f"chunk-{chunk.id}"
        entry = status_map.get(doc_id)
        if entry is None:
            # No existe en el grafo (nunca se insertó o fue deduplicado): a pending.
            chunk.index_status = cm.IndexStatus.pending
            chunk.lightrag_chunk_id = None
            chunk.lightrag_track_id = None
        else:
            lr_status, track_id = entry
            chunk.lightrag_chunk_id = doc_id
            chunk.lightrag_track_id = track_id
            chunk.index_status = _map_status(lr_status)
        counts[chunk.index_status.value] = counts.get(chunk.index_status.value, 0) + 1
    return counts


async def reconcile_all() -> None:
    """Reconcilia todos los ProcessedDocument contra lightrag_doc_status."""
    async with AsyncSessionLocal() as session:
        pd_ids = list(
            (await session.execute(select(cm.ProcessedDocument.id))).scalars().all()
        )

    logger.info(f"Reconciliando {len(pd_ids)} documento(s)…")
    total: dict[str, int] = {}
    for pd_id in pd_ids:
        async with AsyncSessionLocal() as session:
            pd = await session.get(cm.ProcessedDocument, pd_id)
            if pd is None or not pd.lightrag_workspace:
                continue
            chunks = list(
                (
                    await session.execute(
                        select(cm.DocumentChunk).where(
                            cm.DocumentChunk.processed_document_id == pd.id
                        )
                    )
                )
                .scalars()
                .all()
            )
            counts = await apply_status_from_lightrag(session, chunks, pd.lightrag_workspace)
            await session.commit()
            for k, v in counts.items():
                total[k] = total.get(k, 0) + v

    logger.info(f"Reconciliación terminada: {total}")


if __name__ == "__main__":
    asyncio.run(reconcile_all())
