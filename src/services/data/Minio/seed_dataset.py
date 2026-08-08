"""Carga inicial del dataset a MinIO (sustituye al frontend mientras no exista).

Recorre el directorio del dataset donde cada subcarpeta es un padecimiento y
contiene sus PDFs, por ejemplo:

    dataset/textos/
      Appendicitis/           *.pdf
      breast_cancer/          *.pdf
      cholecystitis/          *.pdf
      colorectal cancer/      *.pdf
      total joint replacement/*.pdf

Por cada subcarpeta crea (si no existe) su `Collection` y sube todos sus PDFs a
MinIO creando el `SourceDocument` correspondiente, reutilizando el servicio
`store_pdf`. Es idempotente: re-ejecutarlo no duplica documentos ya subidos.

Uso:
    python3 -m src.services.data.Minio.seed_dataset
    python3 -m src.services.data.Minio.seed_dataset /ruta/a/otro/textos
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from src import settings
from src.db.session import AsyncSessionLocal
from src.logging_config import get_logger
from .store_pdf import get_or_create_collection, store_pdf
from .utils import sanitize_name

logger = get_logger(module_name="minio_seed", DIR="Ingesta")

# Por defecto: <repo>/../ParticipantArtifacts/dataset/textos
DEFAULT_DATASET_DIR = (
    settings.ROOT.parent / "ParticipantArtifacts" / "dataset" / "textos"
)

# Descripción del padecimiento por slug de colección (contexto para el agente/UX).
# Si una carpeta no está aquí, la colección se crea sin descripción.
COLLECTION_DESCRIPTIONS: dict[str, str] = {
    "appendicitis": "Apendicitis aguda",
    "breast_cancer": "Cáncer de mama",
    "cholecystitis": "Colecistitis (inflamación de la vesícula biliar)",
    "colorectal_cancer": "Cáncer colorrectal",
    "total_joint_replacement": "Reemplazo articular y dolor de rodilla",
}


async def seed_directory(dataset_dir: Path) -> None:
    """Sube a MinIO todos los PDFs de cada subcarpeta de `dataset_dir`."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"No existe el directorio del dataset: {dataset_dir}")

    # Subcarpetas = padecimientos, en orden alfabético para logs estables.
    collections = sorted(p for p in dataset_dir.iterdir() if p.is_dir())
    if not collections:
        logger.warning(f"No hay subcarpetas en {dataset_dir}; nada que subir.")
        return

    total_ok = total_fail = 0

    async with AsyncSessionLocal() as session:
        for coll_dir in collections:
            pdfs = sorted(
                p for p in coll_dir.iterdir()
                if p.is_file() and p.suffix.lower() == ".pdf"
            )
            if not pdfs:
                logger.info(f"[{coll_dir.name}] sin PDFs; se omite.")
                continue

            # El nombre de la carpeta es el nombre legible; el slug lo deriva el
            # servicio (p. ej. 'colorectal cancer' -> 'colorectal_cancer').
            description = COLLECTION_DESCRIPTIONS.get(sanitize_name(coll_dir.name).lower())
            collection = await get_or_create_collection(
                session, coll_dir.name, description=description
            )
            await session.commit()  # persiste la colección antes de sus documentos

            logger.info(f"[{collection.slug}] {len(pdfs)} PDF(s) por subir…")
            for pdf in pdfs:
                try:
                    await store_pdf(session, pdf, collection)
                    await session.commit()
                    total_ok += 1
                except Exception as e:
                    await session.rollback()
                    total_fail += 1
                    logger.error(f"[{collection.slug}] falló '{pdf.name}': {e}")

    logger.info(f"Carga terminada: {total_ok} ok, {total_fail} con error.")


async def main() -> None:
    dataset_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_DATASET_DIR
    logger.info(f"Sembrando dataset desde: {dataset_dir}")
    await seed_directory(dataset_dir)


if __name__ == "__main__":
    asyncio.run(main())
