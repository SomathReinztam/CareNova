from src import settings

MINERU_MODEL = "MinerU2.5-Pro"

MINERU_CLOUD_BASE_URL = "https://mineru.net"
MINERU_CLOUD_TOKEN = settings.MINERU_CLOUD_TOKEN
MINERU_CLOUD_MAX_RETRIES = 5
MINERU_CLOUD_POLL_TIMEOUT = 3 * 60
# Re intentos de errores
MINERU_CLOUD_RETRY_BACKOFF = 3

MINERU_CLOUD_MAX_UPLOAD_MB = 10
MINERU_CLOUD_COMPRESS_DPI = 150
MINERU_CLOUD_COMPRESS_QUALITY = 75
MINERU_CLOUD_POLL_INTERVAL = 5

## Modelo: "vlm" (alta precisión), "pipeline" (multilingüe) o "MinerU-HTML".
MINERU_CLOUD_MODEL = "vlm"

MINERU_CLOUD_LANGUAGE = "es"
MINERU_CLOUD_RW_TIMEOUT = 3 * 60

# OSS de mineru.net (Shanghái) puede ser lenta según la red, de ahí el rw alto.
MINERU_CLOUD_CONNECT_TIMEOUT = 15
