from dotenv import load_dotenv
from sqlalchemy import URL
from pathlib import Path
import os

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


AI_TEAM_SERVER_HOST = os.getenv("AI_TEAM_SERVER_HOST")
VLLM_PORT = os.getenv("VLLM_PORT")


MINERU_CLOUD_TOKEN = os.getenv("MINERU_CLOUD_TOKEN")


DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_USER = os.getenv("DB_USER")
DB_PASS = os.getenv("DB_PASS")
DB_NAME = os.getenv("DB_NAME")

NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASS = os.getenv("NEO4J_PASS")
NEO4J_PORT = os.getenv("NEO4J_PORT")
NEO4J_HOST = os.getenv("NEO4J_HOST")


# MinIO (almacenamiento de objetos: PDFs originales y .md procesados)
MINIO_HOST = os.getenv("MINIO_HOST", "localhost")
MINIO_ACCESS_PORT = os.getenv("MINIO_ACCESS_PORT")
MINIO_ROOT_USER = os.getenv("MINIO_ROOT_USER")
MINIO_ROOT_PASSWORD = os.getenv("MINIO_ROOT_PASSWORD")
# TLS: en local (docker-compose) va sin TLS; pon MINIO_SECURE=true en prod.
MINIO_SECURE = os.getenv("MINIO_SECURE", "false").lower() in ("1", "true", "yes")
# Bucket único; cada colección/padecimiento es un prefijo dentro del bucket.
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "carenova-documents")


GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


CARENOVA_DB_CONN_STR = URL.create(
    drivername="postgresql+psycopg_async",
    username=DB_USER,
    password=DB_PASS,
    host=DB_HOST,
    port=DB_PORT,
    database=DB_NAME
)


DDG_HOST_PORT = os.getenv("DDG_HOST_PORT")


# URLs de los subagentes (el agente main les habla por HTTP como si fuera humano).
# En dev cada uno corre en su puerto local; sobreescribibles por entorno en prod.
SUBAGENT_GRAFO_URL = os.getenv("SUBAGENT_GRAFO_URL", "http://localhost:8001")
SUBAGENT_DOCS_URL = os.getenv("SUBAGENT_DOCS_URL", "http://localhost:8002")
SUBAGENT_WEB_URL = os.getenv("SUBAGENT_WEB_URL", "http://localhost:8003")
