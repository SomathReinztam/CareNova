from src import settings

# LLM: vLLM server (gemma-4-26b, OpenAI-compatible)
# getattr con fallback: el path de Gemini (gemini_googleEmb.py) no usa vLLM y no
# debe romperse si VLLM_BASE_URL no está definido en settings/.env.
# Debe incluir /v1: el cliente OpenAI concatena /chat/completions al base_url,
# y vLLM sirve la API OpenAI-compatible bajo /v1.
VLLM_BASE_URL = f"http://{settings.AI_TEAM_SERVER_HOST}:{settings.VLLM_PORT}/v1"
LLM_MODEL = "gemma-4-26b"

# LLM alternativo: Gemini (usado por gemini_googleEmb.py para grafo + embeddings)
GEMINI_LLM_MODEL = "gemini-2.5-flash"

# Embeddings: Gemini (se mantiene para no re-indexar los vectores existentes)
EMBED_DIM = 1536
EMBED_MODEL = "gemini-embedding-001"

# Chunking de LightRAG: nosotros ya chunkeamos con langchain (~2500 tokens), así
# que ponemos el tamaño de chunk de LightRAG por encima para que NO vuelva a
# partir cada chunk, y overlap 0 (el solapamiento ya lo dimos en langchain).
LIGHTRAG_CHUNK_TOKEN_SIZE = 8000
LIGHTRAG_CHUNK_OVERLAP_TOKEN_SIZE = 0

# Concurrencia de indexación, alineada con el server vLLM (--max-num-seqs 8).
# llm_model_max_async: llamadas LLM concurrentes (tope duro, = slots del server).
# max_parallel_insert: cuántos chunks/documentos procesa LightRAG en paralelo.
LIGHTRAG_LLM_MAX_ASYNC = 8
LIGHTRAG_MAX_PARALLEL_INSERT = 8

