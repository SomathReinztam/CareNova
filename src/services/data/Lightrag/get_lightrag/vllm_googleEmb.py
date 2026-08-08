from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, TokenTracker, TiktokenTokenizer
from lightrag.llm.gemini import gemini_embed
from lightrag.llm.openai import openai_complete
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
os.environ["NEO4J_DATABASE"] = "neo4j"   # Community: una sola DB física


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

# Nombres de modelo para la contabilidad de indexación (backend vLLM).
LLM_MODEL_NAME = conf.LLM_MODEL
EMBED_MODEL_NAME = conf.EMBED_MODEL

# La API de embeddings de Gemini no reporta usage de forma fiable, así que los
# tokens de embedding se cuentan localmente (aproximados) con tiktoken.
_embed_tokenizer = TiktokenTokenizer()


async def _llm_model_func(prompt, **kwargs):
    # Inyecta el tracker en cada llamada; openai_complete -> openai_complete_if_cache
    # lo usa para registrar response.usage (prompt/completion/total) de vLLM.
    kwargs["token_tracker"] = llm_tracker
    return await openai_complete(prompt, **kwargs)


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
            llm_model_name=conf.LLM_MODEL,
            llm_model_kwargs={
                "base_url": conf.VLLM_BASE_URL,
                "api_key": "EMPTY",
            },
            embedding_func=gemini_embedding,
            # No re-chunkear: nuestros chunks (langchain) ya vienen dimensionados.
            chunk_token_size=conf.LIGHTRAG_CHUNK_TOKEN_SIZE,
            chunk_overlap_token_size=conf.LIGHTRAG_CHUNK_OVERLAP_TOKEN_SIZE,
            # Concurrencia alineada con --max-num-seqs 4 del server vLLM.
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



