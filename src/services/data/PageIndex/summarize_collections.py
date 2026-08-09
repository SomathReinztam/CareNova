"""Servicio PageIndex (paso 4): resume cada COLECCIÓN (rollup de sus documentos).

Recorre `carenova_collections` y, por cada colección sin resumen
(`summary IS NULL`), arma un listado con los resúmenes de sus documentos
(`ProcessedDocument.summary`) y pide al LLM un resumen del conjunto. Guarda
summary / summary_model / summary_input_tokens / summary_output_tokens /
summary_error, igual que los otros pasos.

DEPENDE de summarize_documents.py: usa los `ProcessedDocument.summary` como
insumo. Una colección cuyos documentos aún no están resumidos se salta (estado
"skipped"). Orden completo del pipeline de resúmenes:

    summarize_nodes -> summarize_documents -> summarize_collections

Uso:
    python3 -m src.services.data.PageIndex.summarize_collections
    python3 -m src.services.data.PageIndex.summarize_collections --no-retry-errored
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
from .summarizer import COLLECTION_ROLLUP_PROMPT, get_summary_llm, summarize_prompt

logger = get_logger(module_name="pageindex_coll_summary", DIR="PageIndex")


async def _build_body(session: AsyncSession, collection_id) -> str | None:
    """Arma el listado '- nombre_documento: resumen' de la colección.

    Une ProcessedDocument -> SourceDocument (para el nombre y la pertenencia a la
    colección). Devuelve None si la colección no tiene NINGÚN documento con
    resumen todavía (=> aún no corrió summarize_documents para ellos).
    """
    rows = (
        await session.execute(
            select(cm.SourceDocument.sanitized_name, cm.ProcessedDocument.summary)
            .join(
                cm.ProcessedDocument,
                cm.ProcessedDocument.document_id == cm.SourceDocument.id,
            )
            .where(
                cm.SourceDocument.collection_id == collection_id,
                cm.ProcessedDocument.summary.is_not(None),
            )
            .order_by(cm.SourceDocument.sanitized_name)
        )
    ).all()

    if not rows:
        return None

    lines = [f"- {(name or '').strip()}: {summary.strip()}" for name, summary in rows]
    body = "\n".join(lines)
    if len(body) > conf.ROLLUP_MAX_BODY_CHARS:
        logger.warning(
            f"colección {collection_id}: listado de {len(body)} chars truncado a "
            f"{conf.ROLLUP_MAX_BODY_CHARS} para el rollup."
        )
        body = body[: conf.ROLLUP_MAX_BODY_CHARS]
    return body


async def _summarize_one_collection(cid, llm, semaphore: asyncio.Semaphore):
    """Resume una sola colección en su PROPIA sesión. Devuelve (estado, in_tok, out_tok).

    `estado`: "ok", "skipped" (sin documentos resumidos aún), "fail", "noop".
    """
    async with semaphore:
        async with AsyncSessionLocal() as session:
            coll = await session.get(cm.Collection, cid)
            if coll is None or coll.summary is not None:
                return "noop", 0, 0

            try:
                body = await _build_body(session, cid)
                if body is None:
                    logger.info(f"colección {cid}: sin documentos resumidos todavía; se omite.")
                    return "skipped", 0, 0

                prompt = COLLECTION_ROLLUP_PROMPT.format(
                    name=coll.name or coll.slug, body=body
                )
                text, i_tok, o_tok = await summarize_prompt(llm, prompt)
                if not text:
                    raise RuntimeError("el LLM devolvió un resumen vacío")

                coll.summary = text
                coll.summary_model = conf.PAGEINDEX_MODEL
                coll.summary_input_tokens = i_tok
                coll.summary_output_tokens = o_tok
                coll.summary_error = None
                await session.commit()
                return "ok", i_tok or 0, o_tok or 0

            except Exception as e:
                await session.rollback()
                coll = await session.get(cm.Collection, cid)
                if coll is not None:
                    coll.summary_error = str(e)[:2000]
                    await session.commit()
                logger.error(f"colección {cid}: falló el resumen: {e}")
                return "fail", 0, 0


async def summarize_all_pending(
    *,
    retry_errored: bool = True,
    limit: int | None = None,
) -> tuple[int, int, int]:
    """Resume todas las colecciones con `summary IS NULL`, en paralelo.

    retry_errored=False salta las que ya fallaron antes (summary_error != NULL).
    Devuelve (resumidas, saltadas_sin_documentos, fallidas).
    """
    async with AsyncSessionLocal() as session:
        q = select(cm.Collection.id).where(cm.Collection.summary.is_(None))
        if not retry_errored:
            q = q.where(cm.Collection.summary_error.is_(None))
        if limit:
            q = q.limit(limit)
        coll_ids = list((await session.execute(q)).scalars().all())

    logger.info(
        f"{len(coll_ids)} colección(es) por resumir (modelo={conf.PAGEINDEX_MODEL}, "
        f"concurrencia={conf.ROLLUP_CONCURRENCY})."
    )
    if not coll_ids:
        return 0, 0, 0

    llm = get_summary_llm()
    semaphore = asyncio.Semaphore(conf.ROLLUP_CONCURRENCY)

    tasks = [_summarize_one_collection(cid, llm, semaphore) for cid in coll_ids]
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
        f"Resúmenes de colección terminados: {ok} ok, {skipped} sin documentos "
        f"resumidos, {fail} con error. Tokens ~ in={in_tokens} out={out_tokens}."
    )
    return ok, skipped, fail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Genera los resúmenes faltantes de colección (rollup).")
    parser.add_argument(
        "--no-retry-errored",
        action="store_true",
        help="No reintentar colecciones que ya fallaron antes (summary_error != NULL).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Máximo de colecciones a procesar.")
    args = parser.parse_args()

    asyncio.run(
        summarize_all_pending(retry_errored=not args.no_retry_errored, limit=args.limit)
    )
