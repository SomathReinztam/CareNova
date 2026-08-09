"""Parámetros del servicio de procesamiento (extracción + chunking)."""

# Equivalencia aproximada para español: ~4 caracteres por token.
CHARS_PER_TOKEN = 4

# Tamaño de chunk pensado para graph-RAG (chunks grandes: más contexto para la
# extracción de entidades/relaciones). ~2500 tokens.
TARGET_TOKENS = 2500
CHUNK_SIZE_CHARS = TARGET_TOKENS * CHARS_PER_TOKEN          # 10000 caracteres

# Solapamiento del 15% para no cortar entidades entre chunks.
CHUNK_OVERLAP_CHARS = int(CHUNK_SIZE_CHARS * 0.15)          # 1500 caracteres

# Cuántos documentos se extraen en paralelo (asyncio.gather + Semaphore). El
# recurso escaso es la API cloud de Mineru (OCR, en Singapur): un valor bajo
# evita saturarla y agotar el pool de conexiones de la DB. Los PDFs de solo
# texto (PdfInspector, local) son rápidos y ya no quedan bloqueados detrás de
# un OCR lento gracias a la concurrencia.
PROCESS_CONCURRENCY = 4
