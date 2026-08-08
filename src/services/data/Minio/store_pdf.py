"""Servicio de ingesta: recibe PDFs, los guarda en MinIO y crea el registro
`SourceDocument` en Postgres.

Es el primer paso del pipeline (antes de PdfInspector/Mineru):

    PDF (disco o bytes del frontend)
      -> get_or_create_collection(padecimiento)
      -> subir a MinIO  (bucket único, prefijo = slug de la colección)
      -> INSERT SourceDocument (status=uploaded)

El cliente de MinIO es síncrono; sus llamadas de red se ejecutan en un hilo con
`asyncio.to_thread` para no bloquear el event loop.
"""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

from minio import Minio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db import carenova_models as cm
from src.logging_config import get_logger
from . import conf
from .utils import read_pdf_bytes, sanitize_name, sha256_and_size

logger = get_logger(module_name="minio_store", DIR="Ingesta")

_client: Minio | None = None


def _get_client() -> Minio:
    """Cliente MinIO cacheado; asegura que el bucket exista la primera vez."""
    global _client
    if _client is None:
        client = Minio(
            conf.MINIO_ENDPOINT,
            access_key=conf.MINIO_ACCESS_KEY,
            secret_key=conf.MINIO_SECRET_KEY,
            secure=conf.MINIO_SECURE,
        )
        if not client.bucket_exists(conf.MINIO_BUCKET):
            client.make_bucket(conf.MINIO_BUCKET)
            logger.info(f"Bucket '{conf.MINIO_BUCKET}' creado en MinIO.")
        _client = client
    return _client


async def get_or_create_collection(
    session: AsyncSession,
    name: str,
    *,
    description: str | None = None,
) -> cm.Collection:
    """Devuelve la colección (padecimiento) por su slug; la crea si no existe.

    El slug se deriva del nombre con sanitize_name en minúsculas, de modo que
    'Colorectal Cancer' y 'colorectal cancer' apunten a la misma colección.
    """
    slug = sanitize_name(name).lower()
    if not slug:
        raise ValueError(f"Nombre de colección inválido: {name!r}")

    result = await session.execute(
        select(cm.Collection).where(cm.Collection.slug == slug)
    )
    collection = result.scalar_one_or_none()
    if collection is None:
        collection = cm.Collection(slug=slug, name=name, description=description)
        session.add(collection)
        await session.flush()  # asigna el id sin cerrar la transacción
        logger.info(f"Colección creada: {name} (slug={slug}).")
    elif description and not collection.description:
        # Rellena la descripción si la colección ya existía sin ella.
        collection.description = description
        await session.flush()
    return collection


async def store_pdf_bytes(
    session: AsyncSession,
    data: bytes,
    original_filename: str,
    collection: cm.Collection,
) -> cm.SourceDocument:
    """Guarda los bytes de un PDF en MinIO y crea su `SourceDocument`.

    Idempotente: si ya existe un documento con el mismo nombre saneado dentro de
    la colección, devuelve el registro existente sin volver a subir.
    """
    stem = sanitize_name(Path(original_filename).stem)
    if not stem:
        raise ValueError(f"Nombre de archivo inválido: {original_filename!r}")

    # Dedupe a nivel de aplicación (además del UniqueConstraint en la tabla).
    existing = await session.execute(
        select(cm.SourceDocument).where(
            cm.SourceDocument.collection_id == collection.id,
            cm.SourceDocument.sanitized_name == stem,
        )
    )
    doc = existing.scalar_one_or_none()
    if doc is not None:
        logger.info(f"'{stem}' ya existe en la colección '{collection.slug}'; se reutiliza.")
        return doc

    checksum, size = sha256_and_size(data)
    # prefijo = slug de la colección -> mismo esquema que la carpeta local.
    object_key = f"{collection.slug}/{stem}.pdf"

    client = _get_client()
    await asyncio.to_thread(
        client.put_object,
        conf.MINIO_BUCKET,
        object_key,
        io.BytesIO(data),
        length=size,
        content_type=conf.PDF_CONTENT_TYPE,
    )
    logger.info(f"Subido a MinIO: {conf.MINIO_BUCKET}/{object_key} ({size} bytes).")

    doc = cm.SourceDocument(
        collection_id=collection.id,
        file_type=cm.FileType.pdf,
        minio_bucket=conf.MINIO_BUCKET,
        minio_object_key=object_key,
        original_filename=original_filename,
        sanitized_name=stem,
        size_bytes=size,
        checksum_sha256=checksum,
        status=cm.DocumentStatus.uploaded,
    )
    session.add(doc)
    await session.flush()  # asigna el id; el commit lo controla el caller
    return doc


async def store_pdf(
    session: AsyncSession,
    pdf_path: str | Path,
    collection: cm.Collection,
) -> cm.SourceDocument:
    """Variante que lee el PDF desde disco y delega en `store_pdf_bytes`."""
    data = read_pdf_bytes(pdf_path)
    return await store_pdf_bytes(session, data, Path(pdf_path).name, collection)


async def download_to_path(
    object_key: str,
    dest_path: str | Path,
    *,
    bucket: str | None = None,
) -> Path:
    """Descarga un objeto de MinIO a un archivo local (p. ej. un directorio temp).

    Lo usa el servicio de procesamiento para bajar el PDF antes de pasarlo a
    PdfInspector/Mineru, que leen desde disco.
    """
    bucket = bucket or conf.MINIO_BUCKET
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    client = _get_client()

    # Reintenta ante fallos transitorios de red (p. ej. "write operation timed out").
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            await asyncio.to_thread(client.fget_object, bucket, object_key, str(dest_path))
            return dest_path
        except Exception as e:  # noqa: BLE001 - transitorio; reintentamos
            last_err = e
            logger.warning(f"descarga intento {attempt}/3 falló para '{object_key}': {e}")
            await asyncio.sleep(attempt)  # backoff simple: 1s, 2s
    raise last_err


async def download_text(
    object_key: str,
    *,
    bucket: str | None = None,
    encoding: str = "utf-8",
) -> str:
    """Descarga un objeto de texto de MinIO y lo devuelve como str (sin disco).

    Lo usa el chunker para leer el .md ya procesado a partir de su object_key.
    """
    bucket = bucket or conf.MINIO_BUCKET
    client = _get_client()

    def _get() -> str:
        resp = client.get_object(bucket, object_key)
        try:
            return resp.read().decode(encoding)
        finally:
            resp.close()
            resp.release_conn()

    return await asyncio.to_thread(_get)


async def store_markdown(
    session: AsyncSession,
    source_document: cm.SourceDocument,
    md_text: str,
    engine: cm.ProcessingEngine,
    *,
    workspace: str,
) -> cm.ProcessedDocument:
    """Sube el `.md` procesado a MinIO y crea/actualiza su `ProcessedDocument`.

    El object_key del markdown reutiliza el prefijo (slug) y el stem del PDF
    original, cambiando solo la extensión: `slug/nombre.pdf` -> `slug/nombre.md`.
    Idempotente: si ya existe un ProcessedDocument para este documento, lo
    actualiza (re-subir sobrescribe el mismo object_key).
    """
    data = md_text.encode("utf-8")
    md_key = source_document.minio_object_key.rsplit(".", 1)[0] + ".md"

    client = _get_client()
    await asyncio.to_thread(
        client.put_object,
        conf.MINIO_BUCKET,
        md_key,
        io.BytesIO(data),
        length=len(data),
        content_type=conf.MD_CONTENT_TYPE,
    )
    logger.info(f"Markdown subido a MinIO: {conf.MINIO_BUCKET}/{md_key} ({len(data)} bytes).")

    existing = await session.execute(
        select(cm.ProcessedDocument).where(
            cm.ProcessedDocument.document_id == source_document.id
        )
    )
    pd = existing.scalar_one_or_none()
    if pd is None:
        pd = cm.ProcessedDocument(document_id=source_document.id)
        session.add(pd)
    pd.engine = engine
    pd.md_minio_bucket = conf.MINIO_BUCKET
    pd.md_minio_object_key = md_key
    pd.lightrag_workspace = workspace
    await session.flush()
    return pd
