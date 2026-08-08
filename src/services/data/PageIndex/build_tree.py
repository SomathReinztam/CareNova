"""Servicio PageIndex (paso 1): construye la ESTRUCTURA del árbol semántico.

Paso paralelo a la indexación en LightRAG (ambos parten del ProcessedDocument):

    ProcessedDocument (.md en MinIO)
      -> descargar el .md a un directorio temporal
      -> pageindex.md_to_tree(.md)               # SOLO estructura, sin LLM
      -> recorrer el árbol y persistir DocumentTreeNode[] (adjacency list)

Cada nodo (capítulo/sección/subsección) se guarda como una fila con `parent_id`
apuntando a su padre (NULL en la raíz) y el texto crudo de la sección en
`content`. Los RESÚMENES NO se generan aquí: los hace `summarize_nodes.py` en un
paso aparte (reintentable por-nodo, con conteo de tokens y registro de errores).

PageIndex está vendorizado en `src/vendor/pageindex` (basta con clonar CareNova).

Uso:
    python3 -m src.services.data.PageIndex.build_tree   # los que no tienen árbol
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from sqlalchemy import delete, exists, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db import carenova_models as cm
from src.db.session import AsyncSessionLocal
from src.logging_config import get_logger
from ..Minio.store_pdf import download_to_path

logger = get_logger(module_name="pageindex_tree", DIR="PageIndex")

# Construir solo la estructura no llama al LLM, así que no hace falta configurar
# credenciales aquí (eso vive en summarize_nodes.py).
from src.vendor.pageindex.page_index_md import md_to_tree


async def _insert_nodes(
    session: AsyncSession,
    processed_document_id,
    nodes: list[dict],
    parent_id,
    depth: int,
) -> int:
    """Inserta recursivamente una lista de nodos hermanos y devuelve el total.

    Hace flush por nodo para obtener su `id` (server_default gen_random_uuid)
    antes de bajar a sus hijos, que lo reciben como `parent_id`. `summary` queda
    NULL a propósito: lo llena summarize_nodes.py.
    """
    total = 0
    for order, node in enumerate(nodes):
        db_node = cm.DocumentTreeNode(
            processed_document_id=processed_document_id,
            parent_id=parent_id,
            node_id=str(node.get("node_id") or f"{depth}-{order}"),
            title=node.get("title") or "(sin título)",
            content=node.get("text"),
            line_num=node.get("line_num"),
            depth=depth,
            sibling_order=order,
        )
        session.add(db_node)
        await session.flush()  # asigna db_node.id
        total += 1

        children = node.get("nodes")
        if children:
            total += await _insert_nodes(
                session, processed_document_id, children, db_node.id, depth + 1
            )
    return total


async def build_tree_for_processed_document(
    session: AsyncSession,
    processed_document: cm.ProcessedDocument,
    *,
    force: bool = False,
) -> int:
    """Construye y persiste la estructura del árbol de un ProcessedDocument.

    Devuelve el número de nodos creados. Idempotente: si el documento ya tiene
    árbol, se omite (con `force=True` se borra y reconstruye). Controla su propia
    transacción: commit al terminar, rollback + re-raise ante error.
    """
    pd_id = processed_document.id

    already = await session.scalar(
        select(func.count())
        .select_from(cm.DocumentTreeNode)
        .where(cm.DocumentTreeNode.processed_document_id == pd_id)
    )
    if already and not force:
        logger.info(f"ProcessedDocument {pd_id} ya tiene árbol ({already} nodos); se omite.")
        return 0

    try:
        with tempfile.TemporaryDirectory(prefix="carenova_pageindex_") as tmp:
            md_local = Path(tmp) / Path(processed_document.md_minio_object_key).name
            await download_to_path(
                processed_document.md_minio_object_key,
                md_local,
                bucket=processed_document.md_minio_bucket,
            )

            # Solo estructura: sin resúmenes, con el texto de cada nodo.
            result = await md_to_tree(
                md_path=str(md_local),
                if_add_node_summary="no",
                if_add_node_text="yes",
                if_add_node_id="yes",
            )

        structure = result.get("structure") or []

        if force and already:
            await session.execute(
                delete(cm.DocumentTreeNode).where(
                    cm.DocumentTreeNode.processed_document_id == pd_id
                )
            )

        count = await _insert_nodes(session, pd_id, structure, None, 0)
        await session.commit()
        logger.info(
            f"[{processed_document.lightrag_workspace}] árbol PageIndex de "
            f"doc {pd_id}: {count} nodo(s) creados (sin resumir todavía)."
        )
        return count

    except Exception as e:
        await session.rollback()
        logger.error(f"Falló el árbol PageIndex de doc {pd_id}: {e}")
        raise


async def build_all_pending() -> None:
    """Construye la estructura de todos los ProcessedDocument que aún no la tienen."""
    async with AsyncSessionLocal() as session:
        has_tree = exists().where(
            cm.DocumentTreeNode.processed_document_id == cm.ProcessedDocument.id
        )
        pd_ids = list(
            (await session.execute(
                select(cm.ProcessedDocument.id).where(~has_tree)
            )).scalars().all()
        )

    logger.info(f"{len(pd_ids)} documento(s) sin árbol PageIndex.")
    ok = fail = 0
    for pd_id in pd_ids:
        async with AsyncSessionLocal() as session:
            pd = await session.get(cm.ProcessedDocument, pd_id)
            if pd is None:
                continue
            try:
                await build_tree_for_processed_document(session, pd)
                ok += 1
            except Exception:
                fail += 1  # ya se logueó dentro

    logger.info(f"Árboles PageIndex terminados: {ok} ok, {fail} con error.")


if __name__ == "__main__":
    asyncio.run(build_all_pending())
