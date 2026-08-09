import json
import os
from typing import List, Literal, Optional

from langchain_core.tools import BaseTool, StructuredTool
from lightrag import LightRAG, QueryParam
from pydantic import BaseModel, Field
from sqlalchemy import select

from src import settings
from src.db import carenova_models as cm
from src.db.session import AsyncSessionLocal
from . import conf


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
    """Tools sobre el grafo de conocimiento (LightRAG), con filtrado por colección.

    LightRAG aísla los datos por WORKSPACE a nivel de INSTANCIA (una instancia por
    colección == slug), no por parámetro de query. Por eso esta toolkit recibe la
    FÁBRICA `get_rag` (async: slug -> LightRAG) en vez de una instancia fija: así
    puede consultar la colección que el agente elija resolviendo la instancia
    correcta por llamada.
    """

    def __init__(self, get_rag, session_factory=AsyncSessionLocal):
        # get_rag: callable async `slug -> LightRAG` (p. ej. el de
        # services/data/Lightrag/get_lightrag/*). Inyectado para no atar la toolkit
        # a un backend concreto (vLLM vs Gemini) y para poder testear.
        self._get_rag = get_rag
        self._session_factory = session_factory

    # ------------------------------------------------------------------ #
    # Colecciones disponibles (fuente de verdad: carenova_collections).  #
    # ------------------------------------------------------------------ #

    async def _list_collections(self) -> str:
        """Lista las colecciones existentes (slug + nombre + descripción)."""
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    select(
                        cm.Collection.slug,
                        cm.Collection.name,
                        cm.Collection.description,
                    ).order_by(cm.Collection.slug)
                )
            ).all()
        if not rows:
            return "No hay colecciones registradas."
        lines = ["Colecciones disponibles (usa el slug para filtrar):"]
        for slug, name, description in rows:
            desc = f" — {description.strip()}" if description else ""
            lines.append(f"- {slug} ({name}){desc}")
        return "\n".join(lines)

    async def _valid_slugs(self) -> list[str]:
        async with self._session_factory() as session:
            return list(
                (
                    await session.execute(
                        select(cm.Collection.slug).order_by(cm.Collection.slug)
                    )
                ).scalars().all()
            )

    # ------------------------------------------------------------------ #
    # Consulta al grafo, filtrando por colección.                        #
    # ------------------------------------------------------------------ #

    async def _query_one(
        self,
        slug: str,
        query: str,
        mode: Literal["local", "global", "hybrid", "naive", "mix", "bypass"],
    ):
        """Resuelve la instancia de `slug` y consulta su workspace."""
        rag: LightRAG = await self._get_rag(slug)
        return await rag.aquery_data(
            query=query,
            param=QueryParam(
                mode=mode,
                top_k=conf.TOP_K,
                chunk_top_k=conf.CHUNK_TOP_K,
                max_total_tokens=conf.MAX_TOTAL_TOKENS,
            ),
        )

    async def _query_data_lightrag(
        self,
        query: str,
        mode: Literal["local", "global", "hybrid", "naive", "mix", "bypass"],
        collections: Optional[List[str]] = None,
    ) -> str:
        """Consulta el grafo en una o varias colecciones y une los resultados.

        `collections` vacío/omitido => consulta TODAS (más lento/costoso). Slugs
        desconocidos se rechazan con la lista de válidos (el usuario puede haber
        agregado o quitado colecciones).
        """
        valid = await self._valid_slugs()
        if not valid:
            return "No hay colecciones registradas; no hay nada que consultar."

        if not collections:
            targets = valid
        else:
            targets = [s for s in collections if s in valid]
            unknown = [s for s in collections if s not in valid]
            if unknown:
                return (
                    f"Colección(es) no encontrada(s): {', '.join(unknown)}. "
                    f"Colecciones válidas: {', '.join(valid)}."
                )

        results: dict[str, object] = {}
        for slug in targets:
            try:
                results[slug] = await self._query_one(slug, query, mode)
            except Exception as e:
                # Un fallo en una colección no tumba las demás.
                results[slug] = {"status": "error", "message": str(e)}

        return json.dumps(results, ensure_ascii=False, default=str)

    # ------------------------------------------------------------------ #
    # Esquemas y registro de tools.                                      #
    # ------------------------------------------------------------------ #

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
        collections: Optional[List[str]] = Field(
            default=None,
            description=(
                "Slugs de las colecciones donde buscar (obtenlos con 'list_collections'). "
                "Cada colección es un grafo aislado. Si se omite, busca en TODAS "
                "(más lento y costoso): prefiere indicar solo las relevantes."
            ),
        )

    def get_tools(self) -> List[BaseTool]:
        return [
            StructuredTool.from_function(
                name="list_collections",
                description=(
                    "Lista las colecciones (temas/padecimientos) disponibles con su slug, "
                    "nombre y descripción. Úsala primero para saber qué slugs puedes pasar "
                    "a 'query_data_lightrag'. Las colecciones cambian: el usuario puede "
                    "agregar o quitar, así que consúltala en vez de asumir."
                ),
                coroutine=self._list_collections,
                args_schema=None,
            ),
            StructuredTool.from_function(
                name="query_data_lightrag",
                description=(
                    "Consulta el GRAFO DE CONOCIMIENTO (LightRAG) construido a partir de "
                    "los documentos médicos, filtrando por una o varias colecciones. "
                    "Devuelve contexto ya sintetizado —entidades, relaciones y fragmentos "
                    "relevantes— para responder preguntas conceptuales o temáticas. Cada "
                    "colección es un grafo aislado; indica en 'collections' los slugs "
                    "relevantes (de 'list_collections'). Para navegar la ESTRUCTURA de un "
                    "documento concreto usa las tools de PageIndex; para ejecutar Cypher a "
                    "mano usa 'query_graph_cypher'."
                ),
                coroutine=self._query_data_lightrag,
                args_schema=self.QueryDataLightRag,
            ),
        ]
