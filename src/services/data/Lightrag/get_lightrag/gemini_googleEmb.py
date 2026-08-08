"""Instancia de LightRAG que usa Gemini para TODO: extracción del grafo (LLM) y
embeddings.

Variante de `vllm_googleEmb.py`: allí el LLM corre en un servidor vLLM propio y
solo los embeddings son de Gemini. Aquí tanto la construcción del grafo de
conocimiento (entidades/relaciones) como los vectores se hacen con la API de
Gemini (google-genai), sin depender del servidor vLLM.

Almacenamiento (igual que la variante vLLM):
    - KV / doc-status / vectores -> Postgres (tablas lightrag_*)
    - grafo                       -> Neo4j (workspace por colección vía label)
"""

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, TokenTracker, TiktokenTokenizer
from lightrag.llm.gemini import gemini_complete_if_cache, gemini_embed
from .. import conf
from src import settings
import os

# LightRAG lee credenciales de os.environ, no de variables Python.
os.environ["POSTGRES_HOST"] = settings.DB_HOST
os.environ["POSTGRES_PORT"] = str(settings.DB_PORT)
os.environ["POSTGRES_USER"] = settings.DB_USER
os.environ["POSTGRES_PASSWORD"] = settings.DB_PASS
os.environ["POSTGRES_DATABASE"] = settings.DB_NAME

os.environ["NEO4J_URI"] = f"bolt://{settings.NEO4J_HOST}:{settings.NEO4J_PORT}"
os.environ["NEO4J_USERNAME"] = settings.NEO4J_USER
os.environ["NEO4J_PASSWORD"] = settings.NEO4J_PASS
# Neo4j Community solo permite una base física: forzamos la default para que
# LightRAG no intente crear una base por namespace (el aislamiento por colección
# se hace por label de workspace, no por base de datos).
os.environ["NEO4J_DATABASE"] = "neo4j"

os.environ["GEMINI_API_KEY"] = settings.GOOGLE_API_KEY


# Una instancia de LightRAG por workspace (== slug de colección). Neo4j Community
# usa una sola base física; el aislamiento por colección se logra con el label de
# workspace, así que cada colección tiene su propia instancia apuntando a él.
_rags: dict[str, LightRAG] = {}

# Acumuladores globales de tokens. Se leen por delta (snapshot antes/después de
# cada inserción) para atribuir el consumo a cada documento/chunk.
# NO se pasan dentro de llm_model_kwargs: LightRAG hace asdict()/
# deepcopy de esos campos y perdería la referencia al tracker.
llm_tracker = TokenTracker()
embed_tracker = TokenTracker()

# Nombres de modelo para la contabilidad de indexación (backend Gemini).
LLM_MODEL_NAME = conf.GEMINI_LLM_MODEL
EMBED_MODEL_NAME = conf.EMBED_MODEL

# La API de embeddings de Gemini no reporta usage de forma fiable, así que los
# tokens de embedding se cuentan localmente (aproximados) con tiktoken.
_embed_tokenizer = TiktokenTokenizer()


async def _llm_model_func(prompt, system_prompt=None, history_messages=None, **kwargs):
    # Inyecta el tracker y la API key en cada llamada; gemini_complete_if_cache
    # registra response.usage_metadata (prompt/candidates/total) en el tracker.
    kwargs["token_tracker"] = llm_tracker
    return await gemini_complete_if_cache(
        conf.GEMINI_LLM_MODEL,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages or [],
        api_key=settings.GOOGLE_API_KEY,
        **kwargs,
    )


async def _embedding_func(texts, **kwargs):
    n_tokens = sum(len(_embed_tokenizer.encode(t)) for t in texts)
    embed_tracker.add_usage({"prompt_tokens": n_tokens, "total_tokens": n_tokens})
    return await gemini_embed.func(texts, **kwargs)


async def get_rag(workspace: str) -> LightRAG:
    """Devuelve la instancia de LightRAG para un workspace (slug de colección).

    Cachea una instancia por workspace: así el grafo, los vectores y el KV
    quedan aislados por colección (label de workspace en Neo4j, columna
    workspace en Postgres).
    """
    if not workspace or not workspace.strip():
        raise ValueError("Se requiere un workspace (slug de colección) no vacío.")

    if workspace not in _rags:
        gemini_embedding = EmbeddingFunc(
            embedding_dim=conf.EMBED_DIM,
            max_token_size=8000,
            model_name=conf.EMBED_MODEL,
            send_dimensions=True,
            func=_embedding_func,
        )
        rag = LightRAG(
            working_dir=str(settings.ROOT / "data" / "rag_storage" / workspace),
            workspace=workspace,
            llm_model_func=_llm_model_func,
            llm_model_name=conf.GEMINI_LLM_MODEL,
            embedding_func=gemini_embedding,
            # No re-chunkear: nuestros chunks (langchain) ya vienen dimensionados.
            chunk_token_size=conf.LIGHTRAG_CHUNK_TOKEN_SIZE,
            chunk_overlap_token_size=conf.LIGHTRAG_CHUNK_OVERLAP_TOKEN_SIZE,
            # Concurrencia (aplica también si Gemini fuese el backend del grafo).
            llm_model_max_async=conf.LIGHTRAG_LLM_MAX_ASYNC,
            max_parallel_insert=conf.LIGHTRAG_MAX_PARALLEL_INSERT,
            kv_storage="PGKVStorage",
            doc_status_storage="PGDocStatusStorage",
            vector_storage="PGVectorStorage",
            graph_storage="Neo4JStorage",
        )
        await rag.initialize_storages()
        _rags[workspace] = rag
    return _rags[workspace]
