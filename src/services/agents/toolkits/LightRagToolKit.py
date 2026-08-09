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
        query : str = Field(description="")
        mode : Literal["local", "global", "hybrid", "naive", "mix", "bypass"] = Field(description="")


    def get_tools(self) -> List[BaseTool]:
        return [
            StructuredTool.from_function(
                name="query_data_lightrag",
                description="",
                func=self._query_data_lightrag,
                args_schema=self.QueryDataLightRag
            )
        ]


