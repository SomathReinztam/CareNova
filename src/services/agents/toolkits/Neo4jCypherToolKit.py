"""Toolkit de acceso DIRECTO a Neo4j vía Cypher (read-only, con guard de tokens).

A diferencia de LightRagToolKit (que pasa por la API de LightRAG y devuelve
contexto ya sintetizado), esta tool deja al agente escribir Cypher a mano contra
el grafo por el puerto bolt (7687), para exploración libre: contar entidades,
seguir relaciones concretas, filtrar por tipo, etc.

Esquema del grafo (lo puebla LightRAG):
  - Los LABELS de nodo son los SLUGS de colección (aislamiento por workspace):
    p. ej. `appendicitis`, `breast_cancer`, `cholecystitis`, ...
    (descúbrelos con `CALL db.labels()`).
  - Props de nodo: entity_id (nombre/clave), entity_type (person/organization/
    method/...), description, source_id, file_path, created_at.
  - Única relación: DIRECTED, con props description, keywords, weight, source_id,
    file_path, created_at.

Guardas:
  - SOLO LECTURA: la sesión usa READ_ACCESS, así que cualquier escritura
    (CREATE/MERGE/DELETE/SET) falla en el servidor.
  - Tope de tiempo (conf.CYPHER_TIMEOUT_S).
  - Guard de tamaño: si el resultado supera conf.MAX_CYPHER_RESULT_TOKENS, NO se
    devuelven los datos; se le pide al agente replantear la query.
"""

from __future__ import annotations

import asyncio
import json
from typing import List, Optional

import neo4j
from langchain_core.tools import BaseTool, StructuredTool
from neo4j import AsyncGraphDatabase
from pydantic import BaseModel, Field

from src import settings
from . import conf

# tiktoken para el conteo preciso; si no está, se cae al aprox chars/token.
try:
    import tiktoken

    _ENCODER = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - fallback defensivo
    _ENCODER = None


def _count_tokens(text: str) -> int:
    """Cuenta tokens con tiktoken; si no está disponible, aproxima por caracteres."""
    if _ENCODER is not None:
        return len(_ENCODER.encode(text))
    return len(text) // conf.CYPHER_CHARS_PER_TOKEN


class Neo4jCypherToolKit:
    """Tool de Cypher directo (read-only) sobre el grafo de Neo4j."""

    def __init__(self, driver: Optional[neo4j.AsyncDriver] = None, database: str = "neo4j"):
        # Driver inyectable (para tests). Si es None se crea perezosamente desde
        # settings: es un pool de conexiones, así que conviene reutilizarlo.
        self._driver = driver
        self._database = database

    def _get_driver(self) -> neo4j.AsyncDriver:
        if self._driver is None:
            uri = f"bolt://{settings.NEO4J_HOST}:{settings.NEO4J_PORT}"
            self._driver = AsyncGraphDatabase.driver(
                uri, auth=(settings.NEO4J_USER, settings.NEO4J_PASS)
            )
        return self._driver

    async def aclose(self) -> None:
        """Cierra el driver si lo creó esta toolkit."""
        if self._driver is not None:
            await self._driver.close()
            self._driver = None

    # ------------------------------------------------------------------ #

    async def _run_readonly(self, query: str) -> tuple[list, int]:
        """Ejecuta la query en modo lectura acumulando filas hasta el tope de tamaño.

        Devuelve (filas, chars_acumulados). Corta temprano en cuanto los caracteres
        acumulados superan el presupuesto (MAX_CYPHER_RESULT_TOKENS * chars/token)
        para no cargar en memoria un resultado gigante. El guard fino de tokens se
        aplica fuera con el conteo exacto.
        """
        max_chars = conf.MAX_CYPHER_RESULT_TOKENS * conf.CYPHER_CHARS_PER_TOKEN
        driver = self._get_driver()
        rows: list = []
        total_chars = 0
        async with driver.session(
            database=self._database, default_access_mode=neo4j.READ_ACCESS
        ) as session:
            result = await session.run(query)
            async for record in result:
                row = record.data()
                rows.append(row)
                total_chars += len(json.dumps(row, ensure_ascii=False, default=str))
                if total_chars > max_chars:
                    break  # ya sabemos que se pasa; no seguimos leyendo
        return rows, total_chars

    async def _query_graph_cypher(self, query: str) -> str:
        try:
            rows, _ = await asyncio.wait_for(
                self._run_readonly(query), timeout=conf.CYPHER_TIMEOUT_S
            )
        except asyncio.TimeoutError:
            return (
                f"La consulta superó el tiempo límite de {conf.CYPHER_TIMEOUT_S}s y se "
                "abortó. Simplifícala o añade filtros/LIMIT."
            )
        except Exception as e:
            # Errores de Cypher (sintaxis, escritura bloqueada, etc.) como texto
            # legible para que el agente corrija, no como excepción que tumba el turno.
            return f"Error ejecutando Cypher: {e}"

        if not rows:
            return "La consulta se ejecutó correctamente pero no devolvió filas."

        payload = json.dumps(rows, ensure_ascii=False, default=str)
        n_tokens = _count_tokens(payload)
        if n_tokens > conf.MAX_CYPHER_RESULT_TOKENS:
            return (
                f"La consulta devolvió demasiados datos (~{n_tokens} tokens en "
                f"{len(rows)} filas), por encima del límite de "
                f"{conf.MAX_CYPHER_RESULT_TOKENS}. Replantea la query para que devuelva "
                "menos: añade condiciones más específicas, proyecta solo las "
                "propiedades que necesitas (evita `RETURN n` de nodos completos; "
                "prefiere `RETURN n.entity_id, n.description`) o usa LIMIT."
            )
        return payload

    # ------------------------------------------------------------------ #

    class QueryGraphCypher(BaseModel):
        query: str = Field(
            description=(
                "Consulta Cypher de SOLO LECTURA a ejecutar. El grafo lo construye "
                "LightRAG: los labels de nodo son los slugs de colección (descúbrelos con "
                "`CALL db.labels()`); cada nodo tiene entity_id, entity_type, description, "
                "source_id; la única relación es DIRECTED con props description/keywords/"
                "weight. Ejemplo: "
                "`MATCH (n:appendicitis) RETURN n.entity_id, n.entity_type, n.description "
                "LIMIT 25`. Proyecta solo lo necesario y usa LIMIT para no exceder el "
                "límite de tamaño."
            )
        )

    def get_tools(self) -> List[BaseTool]:
        return [
            StructuredTool.from_function(
                name="query_graph_cypher",
                description=(
                    "Ejecuta Cypher de SOLO LECTURA directamente sobre el grafo de "
                    "conocimiento en Neo4j (exploración libre: contar entidades, seguir "
                    "relaciones, filtrar por tipo). Las escrituras están bloqueadas. Si el "
                    "resultado es demasiado grande, la tool no lo devuelve y te pide "
                    "replantear la query con más filtros o LIMIT. Los labels de nodo son "
                    "los slugs de colección; usa `CALL db.labels()` para listarlos. Para "
                    "preguntas en lenguaje natural sin escribir Cypher, usa "
                    "'query_data_lightrag'."
                ),
                coroutine=self._query_graph_cypher,
                args_schema=self.QueryGraphCypher,
            )
        ]
