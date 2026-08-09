"""Configuración del servicio PageIndex (árbol semántico + resúmenes).

El pipeline está en DOS pasos desacoplados:

  1. build_tree.py       -> construye SOLO la estructura del árbol (sin LLM),
                            guardando el texto crudo de cada nodo en `content`.
  2. summarize_nodes.py  -> recorre los nodos sin resumen y los genera con el
                            LLM, guardando tokens gastados y, si falla, el motivo.

**Proveedor del LLM (resúmenes).** Se elige por el nombre del modelo, igual que
en el resto de CareNova:
  - sin prefijo (ej. "gemma-4-26b")  -> vLLM (endpoint compatible con OpenAI)
  - "gemini/<model>"                  -> Google Gemini (usa GOOGLE_API_KEY)
  - "groq/<model>"                    -> Groq (usa GROQ_API_KEY)
Por defecto el vLLM del equipo (gemma-4-26b): muchas llamadas cortas, sin costo
de API ni rate limits.

El paquete `pageindex` está vendorizado en `src/vendor/pageindex` (no hace falta
clonar el repo de PageIndex aparte).
"""

import os

from src import settings

# --- Modelo LLM para los resúmenes -------------------------------------------
# Formato "provider/model" para Gemini/Groq; sin prefijo para vLLM.
PAGEINDEX_MODEL = os.getenv("PAGEINDEX_MODEL", "gemma-4-26b")

# vLLM: endpoint compatible con OpenAI (langchain ChatOpenAI necesita /v1).
VLLM_BASE_URL = f"http://{settings.AI_TEAM_SERVER_HOST}:{settings.VLLM_PORT}/v1"

# Parámetros de generación del resumen.
SUMMARY_TEMPERATURE = float(os.getenv("PAGEINDEX_SUMMARY_TEMPERATURE", "0.2"))
SUMMARY_MAX_TOKENS = int(os.getenv("PAGEINDEX_SUMMARY_MAX_TOKENS", "1024"))

# Cuántos nodos se resumen en paralelo (asyncio.gather + Semaphore). Cada tarea
# usa su propia sesión de DB, así que subir esto acelera cuando el cuello de
# botella es la latencia del LLM. Ojo con los rate limits del proveedor
# (Gemini/Groq) y con la carga del vLLM del equipo.
SUMMARY_CONCURRENCY = int(os.getenv("PAGEINDEX_SUMMARY_CONCURRENCY", "5"))

# Nodos con menos de este umbral (aprox. en tokens) NO llaman al LLM: su propio
# texto se usa como "resumen" (0 tokens gastados). ~4 chars/token como en el
# resto de CareNova.
SUMMARY_TOKEN_THRESHOLD = int(os.getenv("PAGEINDEX_SUMMARY_TOKEN_THRESHOLD", "200"))
CHARS_PER_TOKEN = 4

# --- Rollup: resumen de DOCUMENTO y de COLECCIÓN -----------------------------
# El rollup arma un "cuerpo" con los resúmenes hijos (secciones -> documento,
# documentos -> colección) y pide al LLM un resumen global. Son menos llamadas y
# más grandes que las de nodo, así que la concurrencia por defecto es más baja.
ROLLUP_CONCURRENCY = int(os.getenv("PAGEINDEX_ROLLUP_CONCURRENCY", "3"))

# Guard de contexto: si el cuerpo ensamblado (todos los resúmenes hijos) supera
# este tamaño en caracteres, se trunca antes de mandarlo al LLM y se registra en
# el log. Evita reventar el contexto en documentos/colecciones muy grandes.
ROLLUP_MAX_BODY_CHARS = int(os.getenv("PAGEINDEX_ROLLUP_MAX_BODY_CHARS", "48000"))
