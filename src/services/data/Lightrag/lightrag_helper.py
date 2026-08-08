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


