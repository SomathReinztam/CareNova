"""Servicio PageIndex (paso 3): resume cada DOCUMENTO (rollup de sus nodos).

Recorre `carenova_processed_documents` y, por cada documento sin resumen
(`summary IS NULL`), arma el esquema del documento con los resúmenes de sus
`DocumentTreeNode` (título + resumen, indentado por profundidad) y pide al LLM un
resumen global. Guarda summary / summary_model / summary_input_tokens /
summary_output_tokens / summary_error, igual que summarize_nodes.py.

DEPENDE de summarize_nodes.py: usa los `DocumentTreeNode.summary` como insumo. Un
documento cuyos nodos aún no están resumidos se salta (estado "skipped") con un
mensaje; corre antes summarize_nodes.

Reintento por-documento: cada fila se procesa y confirma por separado, así que
reejecutar retoma solo los que siguen sin resumen (incluidos los que fallaron).

Uso:
    python3 -m src.services.data.PageIndex.summarize_documents
    python3 -m src.services.data.PageIndex.summarize_documents --no-retry-errored
"""

from __future__ import annotations

import argparse
import asyncio

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db import carenova_models as cm
from src.db.session import AsyncSessionLocal
from src.logging_config import get_logger
from . import conf
from .summarizer import DOC_ROLLUP_PROMPT, get_summary_llm, summarize_prompt

logger = get_logger(module_name="pageindex_doc_summary", DIR="PageIndex")


async def _build_body(session: AsyncSession, pd_id) -> str | None:
    """Arma el esquema del documento: '- título: resumen' indentado por depth.

    Ordena por `line_num` (posición en el .md = orden de lectura) con fallback a
    (depth, sibling_order). Devuelve None si el documento no tiene NINGÚN nodo con
    resumen todavía (=> aún no corrió summarize_nodes para él).
    """
    rows = (
        await session.execute(
            select(
                cm.DocumentTreeNode.title,
                cm.DocumentTreeNode.summary,
                cm.DocumentTreeNode.depth,
            )
            .where(cm.DocumentTreeNode.processed_document_id == pd_id)
            .order_by(
                cm.DocumentTreeNode.line_num.nulls_last(),
                cm.DocumentTreeNode.depth,
                cm.DocumentTreeNode.sibling_order,
            )
        )
    ).all()

    lines = []
    for title, summary, depth in rows:
        if not summary:
            continue  # nodo aún sin resumir; se omite del esquema
        indent = "  " * max(depth or 0, 0)
        lines.append(f"{indent}- {(title or '').strip()}: {summary.strip()}")

    if not lines:
        return None

    body = "\n".join(lines)
    if len(body) > conf.ROLLUP_MAX_BODY_CHARS:
        logger.warning(
            f"doc {pd_id}: esquema de {len(body)} chars truncado a "
            f"{conf.ROLLUP_MAX_BODY_CHARS} para el rollup."
        )
        body = body[: conf.ROLLUP_MAX_BODY_CHARS]
    return body


async def _summarize_one_document(pd_id, llm, semaphore: asyncio.Semaphore):
    """Resume un solo documento en su PROPIA sesión. Devuelve (estado, in_tok, out_tok).

    `estado`: "ok" (resumido con LLM), "skipped" (sin nodos resumidos aún),
    "fail" (error), "noop" (otro proceso ya lo resumió). El semáforo envuelve
    TODO el trabajo (sesión + LLM) para acotar sesiones abiertas y llamadas al LLM.
    """
    async with semaphore:
        async with AsyncSessionLocal() as session:
            pd = await session.get(cm.ProcessedDocument, pd_id)
            if pd is None or pd.summary is not None:
                return "noop", 0, 0  # otro proceso ya lo hizo

            try:
                body = await _build_body(session, pd_id)
                if body is None:
                    # Aún no hay resúmenes de nodo: no se marca error (no es un
                    # fallo del rollup), se salta para reintentar tras summarize_nodes.
                    logger.info(f"doc {pd_id}: sin nodos resumidos todavía; se omite.")
                    return "skipped", 0, 0

                # Título del documento = nombre saneado del SourceDocument.
                src = await session.get(cm.SourceDocument, pd.document_id)
                title = (src.sanitized_name if src else None) or str(pd_id)

                prompt = DOC_ROLLUP_PROMPT.format(title=title, body=body)
                text, i_tok, o_tok = await summarize_prompt(llm, prompt)
                if not text:
                    raise RuntimeError("el LLM devolvió un resumen vacío")

                pd.summary = text
                pd.summary_model = conf.PAGEINDEX_MODEL
                pd.summary_input_tokens = i_tok
                pd.summary_output_tokens = o_tok
                pd.summary_error = None
                await session.commit()
                return "ok", i_tok or 0, o_tok or 0

            except Exception as e:
                await session.rollback()
                pd = await session.get(cm.ProcessedDocument, pd_id)
                if pd is not None:
                    pd.summary_error = str(e)[:2000]
                    await session.commit()
                logger.error(f"doc {pd_id}: falló el resumen: {e}")
                return "fail", 0, 0


async def summarize_all_pending(
    *,
    retry_errored: bool = True,
    limit: int | None = None,
) -> tuple[int, int, int]:
    """Resume todos los documentos con `summary IS NULL`, en paralelo.

    retry_errored=False salta los que ya fallaron antes (summary_error != NULL).
    Devuelve (resumidos, saltados_sin_nodos, fallidos).
    """
    async with AsyncSessionLocal() as session:
        q = select(cm.ProcessedDocument.id).where(cm.ProcessedDocument.summary.is_(None))
        if not retry_errored:
            q = q.where(cm.ProcessedDocument.summary_error.is_(None))
        if limit:
            q = q.limit(limit)
        pd_ids = list((await session.execute(q)).scalars().all())

    logger.info(
        f"{len(pd_ids)} documento(s) por resumir (modelo={conf.PAGEINDEX_MODEL}, "
        f"concurrencia={conf.ROLLUP_CONCURRENCY})."
    )
    if not pd_ids:
        return 0, 0, 0

    llm = get_summary_llm()
    semaphore = asyncio.Semaphore(conf.ROLLUP_CONCURRENCY)

    tasks = [_summarize_one_document(pd_id, llm, semaphore) for pd_id in pd_ids]
    results = await asyncio.gather(*tasks)

    ok = skipped = fail = 0
    in_tokens = out_tokens = 0
    for status, i_tok, o_tok in results:
        if status == "ok":
            ok += 1
            in_tokens += i_tok
            out_tokens += o_tok
        elif status == "skipped":
            skipped += 1
        elif status == "fail":
            fail += 1

    logger.info(
        f"Resúmenes de documento terminados: {ok} ok, {skipped} sin nodos resumidos, "
        f"{fail} con error. Tokens ~ in={in_tokens} out={out_tokens}."
    )
    return ok, skipped, fail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Genera los resúmenes faltantes de documento (rollup).")
    parser.add_argument(
        "--no-retry-errored",
        action="store_true",
        help="No reintentar documentos que ya fallaron antes (summary_error != NULL).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Máximo de documentos a procesar.")
    args = parser.parse_args()

    asyncio.run(
        summarize_all_pending(retry_errored=not args.no_retry_errored, limit=args.limit)
    )
