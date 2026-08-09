"""Factory de la app FastAPI de un subagente.

Cada subagente se expone en su propio puerto (8001/8002/8003) con el mismo
contrato `POST /ask`. Internamente usa run_agent, así que el intercambio queda
PERSISTIDO en carenova_messages bajo el usuario MAINAGENT (ver bootstrap.py): el
agente principal le habla al subagente igual que un humano le habla al main.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Awaitable, Callable

from fastapi import FastAPI
from langgraph.graph.state import CompiledStateGraph

from src.db.session import AsyncSessionLocal
from src.logging_config import get_logger
from src.services.agents.bootstrap import create_chat, get_or_create_main_agent_user
from src.services.agents.llm import DEFAULT_AGENT_MODEL
from src.services.agents.run_agent import run_agent

from .schemas import AskRequest, AskResponse

logger = get_logger(module_name="subagent_app", DIR="agent")


def _final_answer(messages: list) -> str:
    """Extrae el último texto del asistente de la lista de mensajes JSON."""
    for msg in reversed(messages):
        if msg.get("role") == "Ai" and msg.get("content"):
            content = msg["content"]
            return content if isinstance(content, str) else str(content)
    return ""


def create_subagent_app(
    title: str,
    build_agent: Callable[[], Awaitable[CompiledStateGraph]],
) -> FastAPI:
    """Crea la app de un subagente a partir de su builder de grafo."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # El grafo (con sus tools) se construye una sola vez y se reutiliza.
        logger.info("construyendo subagente '%s'", title)
        app.state.agent = await build_agent()
        logger.info("subagente '%s' listo", title)
        yield

    app = FastAPI(title=title, lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok", "agent": title}

    @app.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest) -> AskResponse:
        async with AsyncSessionLocal() as session:
            # 1) Identidad + chat en su propia transacción (para tener chat_id antes
            #    de que run_agent abra la suya con el advisory lock por chat).
            async with session.begin():
                user_id = await get_or_create_main_agent_user(session)
                chat_id = req.chat_id or await create_chat(session, user_id)

            # 2) Turno del subagente, persistido bajo (MAINAGENT, chat_id).
            result = await run_agent(
                session=session,
                agent=app.state.agent,
                llm_model=DEFAULT_AGENT_MODEL,
                user_id=user_id,
                chat_id=chat_id,
                human_message=req.query,
                skills_initial_state=None,
            )

        return AskResponse(
            answer=_final_answer(result["messages"]),
            chat_id=chat_id,
            messages=result["messages"],
        )

    return app
