"""Tools del agente PRINCIPAL para delegar en los subagentes por HTTP.

El main le habla a cada subagente (8001/8002/8003) igual que el humano le habla
al main por 8000: un `POST /ask {query}` que el subagente atiende con su propio
grafo ReAct y persiste bajo el usuario MAINAGENT (ver bootstrap.py). Cada tool
aquí es ese cliente HTTP, con las descripciones que le dicen al main CUÁNDO usar
cada subagente.

Nota de diseño (a dialogar): por ahora cada llamada abre un chat nuevo con el
subagente (no se reusa chat_id entre llamadas). El intercambio queda igual de
persistido; lo que falta para "memoria continua" por subagente es hilar el
chat_id devuelto a través del estado del main, que se añadirá cuando lo definamos.
"""

from __future__ import annotations

from typing import List

import httpx
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from src import settings
from src.logging_config import get_logger

logger = get_logger(module_name="SubagentToolKit", DIR="agent")


class _AskArgs(BaseModel):
    query: str = Field(
        description=(
            "Pregunta autocontenida para el subagente, en lenguaje natural y con "
            "todo el contexto necesario (el subagente NO ve la conversación con el "
            "paciente). Indica la colección/padecimiento si lo sabes."
        )
    )


class SubagentToolKit:
    """Construye las tools HTTP del main hacia los tres subagentes."""

    def __init__(
        self,
        grafo_url: str | None = None,
        docs_url: str | None = None,
        web_url: str | None = None,
        timeout: float = 120.0,
    ):
        self._grafo_url = grafo_url or settings.SUBAGENT_GRAFO_URL
        self._docs_url = docs_url or settings.SUBAGENT_DOCS_URL
        self._web_url = web_url or settings.SUBAGENT_WEB_URL
        self._timeout = timeout

    async def _ask(self, base_url: str, subagent: str, query: str) -> str:
        """POST /ask a un subagente; devuelve su respuesta o un mensaje de error legible."""
        url = f"{base_url.rstrip('/')}/ask"
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(url, json={"query": query})
                resp.raise_for_status()
                data = resp.json()
        except httpx.ConnectError:
            logger.error("subagente '%s' no responde en %s", subagent, base_url)
            return (
                f"[El subagente '{subagent}' no está disponible ahora ({base_url}). "
                "Continúa sin esa fuente o intenta con otra herramienta.]"
            )
        except httpx.HTTPStatusError as e:
            logger.error("subagente '%s' devolvió %s", subagent, e.response.status_code)
            return f"[El subagente '{subagent}' devolvió un error {e.response.status_code}.]"
        except Exception as e:  # timeout u otros
            logger.error("error consultando subagente '%s': %s", subagent, e)
            return f"[No se pudo consultar al subagente '{subagent}': {e}]"

        return data.get("answer") or "[El subagente respondió vacío.]"

    async def _consultar_grafo(self, query: str) -> str:
        return await self._ask(self._grafo_url, "grafo", query)

    async def _navegar_documentos(self, query: str) -> str:
        return await self._ask(self._docs_url, "documentos", query)

    async def _buscar_web(self, query: str) -> str:
        return await self._ask(self._web_url, "web", query)

    def get_tools(self) -> List[BaseTool]:
        return [
            StructuredTool.from_function(
                name="consultar_grafo",
                description=(
                    "Consulta el GRAFO DE CONOCIMIENTO clínico (LightRAG + Neo4j) para "
                    "preguntas conceptuales o temáticas fundamentadas en el corpus: "
                    "tratamientos, síntomas de alarma, complicaciones, relaciones entre "
                    "entidades. Es tu fuente clínica principal. Devuelve una respuesta "
                    "sintetizada con la colección que la respalda."
                ),
                coroutine=self._consultar_grafo,
                args_schema=_AskArgs,
            ),
            StructuredTool.from_function(
                name="navegar_documentos",
                description=(
                    "Navega la ESTRUCTURA de los documentos (PageIndex, sin embeddings): "
                    "lista colecciones/documentos disponibles o baja a secciones concretas "
                    "de un documento y lee su texto. Úsalo cuando necesites saber qué "
                    "documentos existen o el detalle textual de una sección específica."
                ),
                coroutine=self._navegar_documentos,
                args_schema=_AskArgs,
            ),
            StructuredTool.from_function(
                name="buscar_web",
                description=(
                    "Búsqueda web (DuckDuckGo) SOLO para contexto general/no clínico o "
                    "para complementar cuando el corpus interno no basta. No la uses como "
                    "fuente clínica principal: la verdad clínica está en el grafo y los "
                    "documentos."
                ),
                coroutine=self._buscar_web,
                args_schema=_AskArgs,
            ),
        ]
