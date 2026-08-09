
# ============== 
# LigtRag Conf
# ==============

TOP_K = 60
CHUNK_TOP_K = 20
MAX_TOTAL_TOKENS = 30000


EMBED_DIM    = 1536
EMBED_MODEL  = "gemini-embedding-001"
EMBED_MAX_TOKEN_SIZE = 8000

LLM_MODEL    = "gemini-2.5-flash"


# ==============
# Grafo: Cypher directo a Neo4j
# ==============

# Si el resultado de una query Cypher supera este umbral (en tokens), la tool NO
# devuelve los datos y le pide al agente que replantee la query (más específica,
# proyectando solo lo necesario, o con LIMIT). Evita reventar el contexto del LLM.
MAX_CYPHER_RESULT_TOKENS = 10000

# Cortafuegos de tiempo (s) para una query pesada: aborta si tarda demasiado.
CYPHER_TIMEOUT_S = 30

# Aprox. chars/token para acotar la memoria mientras se acumulan filas antes de
# medir tokens con exactitud (mismo ratio que usa el resto de CareNova).
CYPHER_CHARS_PER_TOKEN = 4



