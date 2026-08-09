"""Subagente Grafo de Conocimiento — puerto 8001.

    uvicorn src.api.apps.grafo:app --port 8001 --reload
"""

from src.api.subagent_app import create_subagent_app
from src.services.agents.subagents.build import build_grafo_agent

app = create_subagent_app(
    title="CareNova · Subagente Grafo de Conocimiento",
    build_agent=build_grafo_agent,
)
