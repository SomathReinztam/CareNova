"""Configuración del servicio de almacenamiento en MinIO."""

from src import settings

# endpoint que espera el cliente de MinIO: "host:puerto" (sin esquema http).
MINIO_ENDPOINT = f"{settings.MINIO_HOST}:{settings.MINIO_ACCESS_PORT}"
MINIO_ACCESS_KEY = settings.MINIO_ROOT_USER
MINIO_SECRET_KEY = settings.MINIO_ROOT_PASSWORD
MINIO_SECURE = settings.MINIO_SECURE
MINIO_BUCKET = settings.MINIO_BUCKET

# Content-Type con el que se guardan los PDFs y los markdown procesados.
PDF_CONTENT_TYPE = "application/pdf"
MD_CONTENT_TYPE = "text/markdown"
