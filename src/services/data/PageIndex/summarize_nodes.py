"""Servicio PageIndex (paso 2): resume los nodos del árbol.

Recorre `carenova_document_tree_nodes` y genera el resumen de los nodos que aún
no lo tienen (`summary IS NULL`), guardando:
  - summary               -> el resumen
  - summary_model         -> qué modelo lo generó (NULL si no se usó LLM)
  - summary_input_tokens  -> tokens de entrada gastados
  - summary_output_tokens -> tokens de salida gastados
  - summary_error         -> motivo si el intento falla (y deja summary en NULL)

Reintento por-nodo: como cada fila se procesa y confirma por separado, volver a
ejecutar retoma solo los que siguen sin resumen (incluidos los que fallaron).
No reconstruye el árbol: eso es de build_tree.py.

Reglas por nodo:
  - sin contenido        -> usa el título como resumen (0 tokens, sin LLM).
  - contenido corto      -> usa el propio texto como resumen (0 tokens, sin LLM).
  - contenido largo      -> llama al LLM (conf.PAGEINDEX_MODEL).

Uso:
    python3 -m src.services.data.PageIndex.summarize_nodes
    python3 -m src.services.data.PageIndex.summarize_nodes --no-retry-errored
"""

from __future__ import annotations

import argparse
import asyncio

from sqlalchemy import select

from src.db import carenova_models as cm
from src.db.session import AsyncSessionLocal
from src.logging_config import get_logger
from . import conf
from .summarizer import get_summary_llm, summarize

logger = get_logger(module_name="pageindex_summary", DIR="PageIndex")

# Umbral en caracteres (aprox. tokens * chars/token) para saltarse el LLM.
_SHORT_CHARS = conf.SUMMARY_TOKEN_THRESHOLD * conf.CHARS_PER_TOKEN


async def _summarize_one_node(
    nid: int,
    llm,
    semaphore: asyncio.Semaphore,
) -> tuple[str, int, int]:
    """Resume un solo nodo en su propia sesión. Devuelve (estado, in_tok, out_tok).

    `estado` es uno de: "with_llm", "skipped", "fail", "noop" (ya resuelto por
    otro proceso). Cada tarea abre su PROPIA sesión: en SQLAlchemy async una
    sesión no se puede compartir entre corutinas concurrentes.

    El semáforo envuelve TODO el trabajo del nodo (sesión + LLM), no solo la
    llamada al LLM. `asyncio.gather` crea de golpe una corrutina por nodo (miles),
    y si cada una abriera su sesión al entrar, se agotaría el pool de conexiones
    (QueuePool). Al gatear el cuerpo completo hay como máximo `CONCURRENCY`
    sesiones abiertas a la vez; el resto espera en el semáforo antes de tocar la DB.
    """
    async with semaphore:
        async with AsyncSessionLocal() as session:
            node = await session.get(cm.DocumentTreeNode, nid)
            if node is None or node.summary is not None:
                return "noop", 0, 0  # otro proceso ya lo hizo

            content = (node.content or "").strip()
            try:
                if not content:
                    # Nodo sin texto (encabezado sin cuerpo): usa el título.
                    node.summary = (node.title or "").strip() or "(sin contenido)"
                    node.summary_model = None
                    node.summary_input_tokens = 0
                    node.summary_output_tokens = 0
                    node.summary_error = None
                    await session.commit()
                    return "skipped", 0, 0
                elif len(content) < _SHORT_CHARS:
                    # Sección corta: su propio texto es el "resumen", sin LLM.
                    node.summary = content
                    node.summary_model = None
                    node.summary_input_tokens = 0
                    node.summary_output_tokens = 0
                    node.summary_error = None
                    await session.commit()
                    return "skipped", 0, 0
                else:
                    text, i_tok, o_tok = await summarize(llm, content)
                    if not text:
                        raise RuntimeError("el LLM devolvió un resumen vacío")
                    node.summary = text
                    node.summary_model = conf.PAGEINDEX_MODEL
                    node.summary_input_tokens = i_tok
                    node.summary_output_tokens = o_tok
                    node.summary_error = None
                    await session.commit()
                    return "with_llm", i_tok or 0, o_tok or 0

            except Exception as e:
                await session.rollback()
                # Registrar el motivo sin perder el resto del progreso.
                node = await session.get(cm.DocumentTreeNode, nid)
                if node is not None:
                    node.summary_error = str(e)[:2000]
                    await session.commit()
                logger.error(f"Nodo {nid}: falló el resumen: {e}")
                return "fail", 0, 0


async def summarize_all_pending(
    *,
    retry_errored: bool = True,
    limit: int | None = None,
) -> tuple[int, int, int]:
    """Resume todos los nodos con `summary IS NULL`, en paralelo.

    retry_errored=False salta los que ya fallaron antes (summary_error != NULL).
    Devuelve (resumidos_con_llm, saltados_sin_llm, fallidos).
    """
    async with AsyncSessionLocal() as session:
        q = select(cm.DocumentTreeNode.id).where(cm.DocumentTreeNode.summary.is_(None))
        if not retry_errored:
            q = q.where(cm.DocumentTreeNode.summary_error.is_(None))
        if limit:
            q = q.limit(limit)
        node_ids = list((await session.execute(q)).scalars().all())

    logger.info(
        f"{len(node_ids)} nodo(s) por resumir (modelo={conf.PAGEINDEX_MODEL}, "
        f"concurrencia={conf.SUMMARY_CONCURRENCY})."
    )

    if not node_ids:
        return 0, 0, 0

    # El cliente LLM se instancia una sola vez y se comparte entre tareas (es
    # seguro: no guarda estado por request). El Semaphore limita cuántas llamadas
    # al LLM van a la vez, como en el patrón de DiscordContext.
    llm = get_summary_llm()
    semaphore = asyncio.Semaphore(conf.SUMMARY_CONCURRENCY)

    tasks = [_summarize_one_node(nid, llm, semaphore) for nid in node_ids]
    results = await asyncio.gather(*tasks)

    with_llm = skipped = fail = 0
    in_tokens = out_tokens = 0
    for status, i_tok, o_tok in results:
        if status == "with_llm":
            with_llm += 1
            in_tokens += i_tok
            out_tokens += o_tok
        elif status == "skipped":
            skipped += 1
        elif status == "fail":
            fail += 1

    logger.info(
        f"Resúmenes terminados: {with_llm} con LLM, {skipped} sin LLM (cortos/vacíos), "
        f"{fail} con error. Tokens ~ in={in_tokens} out={out_tokens}."
    )
    return with_llm, skipped, fail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Genera los resúmenes faltantes del árbol PageIndex.")
    parser.add_argument(
        "--no-retry-errored",
        action="store_true",
        help="No reintentar nodos que ya fallaron antes (summary_error != NULL).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Máximo de nodos a procesar.")
    args = parser.parse_args()

    asyncio.run(
        summarize_all_pending(retry_errored=not args.no_retry_errored, limit=args.limit)
    )
