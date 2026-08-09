"""Subagente Búsqueda Web (MCP DuckDuckGo) — puerto 8003.

Requiere el servicio `duckduckgo-mcp` arriba (docker compose up -d duckduckgo-mcp).

    uvicorn src.api.apps.web:app --port 8003 --reload
"""

from src.api.subagent_app import create_subagent_app
from src.services.agents.subagents.build import build_web_agent

app = create_subagent_app(
    title="CareNova · Subagente Búsqueda Web",
    build_agent=build_web_agent,
)
