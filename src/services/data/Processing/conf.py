"""Parámetros del servicio de procesamiento (extracción + chunking)."""

# Equivalencia aproximada para español: ~4 caracteres por token.
CHARS_PER_TOKEN = 4

# Tamaño de chunk pensado para graph-RAG (chunks grandes: más contexto para la
# extracción de entidades/relaciones). ~2500 tokens.
TARGET_TOKENS = 2500
CHUNK_SIZE_CHARS = TARGET_TOKENS * CHARS_PER_TOKEN          # 10000 caracteres

# Solapamiento del 15% para no cortar entidades entre chunks.
CHUNK_OVERLAP_CHARS = int(CHUNK_SIZE_CHARS * 0.15)          # 1500 caracteres
