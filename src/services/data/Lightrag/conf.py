from src import settings

# LLM: vLLM server (gemma-4-26b, OpenAI-compatible)
# getattr con fallback: el path de Gemini (gemini_googleEmb.py) no usa vLLM y no
# debe romperse si VLLM_BASE_URL no está definido en settings/.env.
VLLM_BASE_URL = f"http://{settings.AI_TEAM_SERVER_HOST}:{settings.VLLM_PORT}"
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

