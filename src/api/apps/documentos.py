"""Subagente Navegador de Documentos (PageIndex) — puerto 8002.

    uvicorn src.api.apps.documentos:app --port 8002 --reload
"""

from src.api.subagent_app import create_subagent_app
from src.services.agents.subagents.build import build_documentos_agent

app = create_subagent_app(
    title="CareNova · Subagente Navegador de Documentos",
    build_agent=build_documentos_agent,
)
