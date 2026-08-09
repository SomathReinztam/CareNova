"""Construcción de los tres subagentes como instancias de baseReActAgent.

Cada builder arma el toolkit correspondiente, le enchufa el LLM del agente
(Groq Llama 70B por defecto) y compila un grafo ReAct con su system prompt.
Se llaman UNA vez al arrancar cada app (en el lifespan) y el grafo se reutiliza
entre requests.
"""

from __future__ import annotations

from langgraph.graph.state import CompiledStateGraph

from src.services.agents.graphs.baseReAct import baseReActAgent
from src.services.agents.graphs.baseState import BaseReActState
from src.services.agents.llm import get_agent_llm
from src.services.agents.toolkits.LightRagToolKit import LightRagToolKit
from src.services.agents.toolkits.Neo4jCypherToolKit import Neo4jCypherToolKit
from src.services.agents.toolkits.PageIndexToolKit import PageIndexToolKit
from src.services.agents.toolkits.duck_mcp_tools import fetch_ddg_mcp_tools

# Backend de LightRAG para consultar: usa Gemini (solo requiere GOOGLE_API_KEY),
# no el vLLM del equipo. La síntesis final la hace el LLM permitido del subagente.
from src.services.data.Lightrag.get_lightrag.gemini_googleEmb import get_rag

from . import prompts


async def build_grafo_agent() -> CompiledStateGraph:
    """Subagente del grafo de conocimiento: LightRAG + Cypher directo a Neo4j."""
    tools = LightRagToolKit(get_rag=get_rag).get_tools() + Neo4jCypherToolKit().get_tools()
    return await baseReActAgent(
        llm=get_agent_llm(),
        tools=tools,
        AgentState=BaseReActState,
        system_prompt_template=prompts.GRAFO_PROMPT,
    )


async def build_documentos_agent() -> CompiledStateGraph:
    """Subagente de navegación jerárquica (PageIndex, sin embeddings)."""
    tools = PageIndexToolKit().get_tools()
    return await baseReActAgent(
        llm=get_agent_llm(),
        tools=tools,
        AgentState=BaseReActState,
        system_prompt_template=prompts.DOCUMENTOS_PROMPT,
    )


async def build_web_agent() -> CompiledStateGraph:
    """Subagente de búsqueda web (MCP de DuckDuckGo)."""
    tools = await fetch_ddg_mcp_tools()  # requiere el servicio duckduckgo-mcp arriba
    return await baseReActAgent(
        llm=get_agent_llm(),
        tools=tools,
        AgentState=BaseReActState,
        system_prompt_template=prompts.WEB_PROMPT,
    )
