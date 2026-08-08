from sqlalchemy.ext.asyncio import AsyncSession
from lightrag import LightRAG
from lightrag.base import DocStatus
from sqlalchemy import select

from src.db import lightrag_models as lm
from src.db import carenova_models as cm
import re


def sanitize_name(name: str) -> str:
    """Sanea el nombre del archivo eliminando acentos, caracteres especiales y espacios."""
    a_repl = {
        "á": "a",
        "é": "e",
        "í": "i",
        "ó": "o",
        "ú": "u",
        "ñ": "n",
        "Á": "A",
        "É": "E",
        "Í": "I",
        "Ó": "O",
        "Ú": "U",
        "Ñ": "N",
    }
    for k, v in a_repl.items():
        name = name.replace(k, v)

    # Reemplazar caracteres no alfanuméricos por guion bajo
    clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", name)
    # Reemplazar múltiples guiones bajos consecutivos por uno solo
    clean = re.sub(r"_+", "_", clean)
    return clean.strip("_")




async def insert_chunk_to_lightrag(
    lightrag: LightRAG,
    chunk_content: str,
    chunk_id: str,
    *,
    file_path: str = "/",
) -> tuple[str, str]:
    """Inserta un chunk como documento en LightRAG y devuelve (doc_id, track_id).

    - `doc_id` es determinista (`chunk-{chunk_id}`), así reinsertar el mismo
      chunk es idempotente en LightRAG.
    - `file_path` se usa solo para citación/procedencia dentro del grafo.

    No toca la base de datos de la app: la actualización del `DocumentChunk`
    (track_id, estado) la hace el orquestador `index_document.py`, que controla
    la sesión y la transacción.
    """
    doc_id = f"chunk-{chunk_id}"
    track_id = await lightrag.ainsert(
        chunk_content,
        ids=doc_id,
        file_paths=file_path,
    )
    return doc_id, track_id


async def insert_chunks_to_lightrag(
    lightrag: LightRAG,
    contents: list[str],
    chunk_ids: list[str],
    file_paths: list[str],
) -> tuple[list[str], str]:
    """Inserta VARIOS chunks en un solo `ainsert` (por lotes) y devuelve
    (doc_ids, track_id).

    Pasar la lista completa en una llamada deja que LightRAG procese los chunks
    en paralelo internamente (según `max_parallel_insert` y `llm_model_max_async`),
    aprovechando el batching continuo del servidor vLLM. Lanzar `ainsert` en
    paralelo desde fuera, en cambio, chocaría con el lock "pipeline busy".

    - `doc_ids` es determinista (`chunk-{chunk_id}`) y único por chunk.
    - `file_paths` DEBE ser único por chunk: LightRAG deduplica por basename del
      file_path ("same basename → duplicate"), así que repetir el mismo file_path
      haría que solo el primer chunk se procese y el resto queden como `dup-…`.
    - `track_id` es uno solo para todo el lote (LightRAG devuelve uno por llamada).
    """
    if len(file_paths) != len(contents):
        raise ValueError("file_paths debe tener un elemento por chunk (único).")
    doc_ids = [f"chunk-{cid}" for cid in chunk_ids]
    track_id = await lightrag.ainsert(
        contents,
        ids=doc_ids,
        file_paths=file_paths,
    )
    return doc_ids, track_id


async def find_lightrag_id_by_track_id(
    Asession: AsyncSession,
    track_id: str,
    *,
    workspace: str | None = None,
    only_processed: bool = True,
) -> str | None:
    """Dado el track_id devuelto por `LightRAG.ainsert`, encuentra el id del
    documento dentro de LightRAG (columna `id` de `lightrag_doc_status`).

    Cuando LightRAG termina de procesar un `ainsert`, deja una fila en
    `lightrag_doc_status` con ese `track_id`, el `id` del documento y su
    `status` (pending -> processing -> processed | failed).

    Args:
        Asession: sesión async de SQLAlchemy.
        track_id: el valor que devolvió `ainsert` (guardado en
            `DocumentChunk.lightrag_track_id`).
        workspace: si se indica, restringe la búsqueda a ese workspace
            (== slug de la colección). Recomendado cuando hay varias colecciones.
        only_processed: si True (por defecto), solo devuelve el id cuando el
            documento ya está en estado `processed`; si aún está pendiente,
            devuelve None.

    Returns:
        El id del documento en LightRAG, o None si todavía no existe / no se
        ha terminado de procesar.
    """
    stmt = select(lm.LightRagDocStatus.id).where(
        lm.LightRagDocStatus.track_id == track_id
    )
    if workspace is not None:
        stmt = stmt.where(lm.LightRagDocStatus.workspace == workspace)
    if only_processed:
        stmt = stmt.where(lm.LightRagDocStatus.status == DocStatus.PROCESSED.value)

    async with Asession as session:
        result = await session.execute(stmt)
        # first() y no scalar_one(): un mismo track_id podría cubrir varios ids
        # si algún ainsert recibiera múltiples documentos a la vez.
        return result.scalars().first()


async def get_lightrag_status_by_track_id(
    Asession: AsyncSession,
    track_id: str,
    *,
    workspace: str | None = None,
) -> str | None:
    """Devuelve el `status` del documento en LightRAG para un `track_id`.

    Útil para saber en qué punto del pipeline va un chunk sin exigir que ya
    esté procesado: pending -> processing -> processed | failed.

    Args:
        Asession: sesión async de SQLAlchemy.
        track_id: el valor que devolvió `ainsert` (guardado en
            `DocumentChunk.lightrag_track_id`).
        workspace: si se indica, restringe la búsqueda a ese workspace
            (== slug de la colección).

    Returns:
        El status como string (p. ej. 'processed'), o None si LightRAG aún no
        ha registrado ninguna fila para ese track_id.
    """
    stmt = select(lm.LightRagDocStatus.status).where(
        lm.LightRagDocStatus.track_id == track_id
    )
    if workspace is not None:
        stmt = stmt.where(lm.LightRagDocStatus.workspace == workspace)

    async with Asession as session:
        result = await session.execute(stmt)
        return result.scalars().first()


