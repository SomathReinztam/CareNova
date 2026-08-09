from typing import Literal, TypedDict, List
from pydantic import BaseModel, Field
from lightrag import LightRAG, QueryParam
from langchain_core.tools import StructuredTool, BaseTool
from src import settings
from . import conf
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



class LightRagToolKit:
    def __init__(self, rag : LightRAG):
        self.rag = rag

    # TODO: como se filtra por colecciones ?
    async def _query_data_lightrag(
            self, 
            mode : Literal["local", "global", "hybrid", "naive", "mix", "bypass"], 
            query : str
    ):
        try:
            response = await self.rag.aquery_data(
                query=query, 
                param=QueryParam(
                    mode=mode,
                    top_k=conf.TOP_K,
                    chunk_top_k=conf.CHUNK_TOP_K,
                    max_total_tokens=conf.MAX_TOTAL_TOKENS,
                )
            )
            return response
        except Exception as e:
            return f"{e}"


    # ===============================

    class QueryDataLightRag(BaseModel):
        query: str = Field(
            description=(
                "Pregunta en lenguaje natural sobre el contenido de los documentos "
                "médicos (p. ej. 'tratamiento de la apendicitis no complicada'). No es "
                "Cypher: describe lo que quieres saber, no cómo recuperarlo."
            )
        )
        mode: Literal["local", "global", "hybrid", "naive", "mix", "bypass"] = Field(
            description=(
                "Estrategia de recuperación sobre el grafo de conocimiento:\n"
                "- 'mix': grafo + búsqueda vectorial. La más completa; úsala por defecto.\n"
                "- 'hybrid': combina 'local' + 'global' (sin la parte vectorial pura).\n"
                "- 'local': centrado en entidades concretas y su vecindario (detalles "
                "específicos: un fármaco, una técnica, un valor).\n"
                "- 'global': temas y relaciones de alto nivel (visión panorámica: "
                "'¿cuáles son los enfoques de tratamiento?').\n"
                "- 'naive': búsqueda vectorial simple sobre los fragmentos, sin usar el "
                "grafo.\n"
                "- 'bypass': sin recuperación; pasa la pregunta directa al LLM (solo si no "
                "necesitas contexto del corpus)."
            )
        )


    def get_tools(self) -> List[BaseTool]:
        return [
            StructuredTool.from_function(
                name="query_data_lightrag",
                description=(
                    "Consulta el GRAFO DE CONOCIMIENTO (LightRAG) construido a partir de "
                    "todos los documentos médicos. Devuelve contexto ya sintetizado "
                    "—entidades, relaciones y fragmentos relevantes— para responder "
                    "preguntas conceptuales o temáticas sobre el corpus. Úsala cuando la "
                    "pregunta cruza varios documentos o entidades. Para navegar la "
                    "ESTRUCTURA de un documento concreto usa las tools de PageIndex; para "
                    "ejecutar Cypher a mano sobre el grafo usa 'query_graph_cypher'."
                ),
                coroutine=self._query_data_lightrag,
                args_schema=self.QueryDataLightRag
            )
        ]


