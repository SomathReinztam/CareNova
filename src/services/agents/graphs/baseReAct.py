from typing import List, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.types import RetryPolicy

from langgraph.prebuilt import ToolNode
from langgraph.graph.state import CompiledStateGraph
from langgraph.graph import StateGraph, START, END

from src.logging_config import get_logger
from .baseState import BaseReActState

logger = get_logger(module_name="baseReAct", DIR="agent")

# Reintentos ante errores transitorios del proveedor (rate limits de Groq/Gemini,
# cortes de red). Aplica tanto al nodo del LLM como al de tools.
retry_policy = RetryPolicy(
    max_attempts=3,          # primer intento + 2 reintentos
    initial_interval=1.0,    # segundos antes del primer reintento
    backoff_factor=2.0,      # multiplicador entre reintentos
)


def _build_system_message(state: BaseReActState, system_prompt_template: str) -> SystemMessage:
    """Arma el SystemMessage del turno, inyectando el estado `skills` si existe.

    El system prompt NO se guarda en el estado: se reconstruye en cada llamada al
    LLM. Así evitamos duplicarlo en el historial y que `run_agent` lo cuente como
    un mensaje "nuevo" al persistir.
    """
    skills = state.get("skills") or {}
    content = system_prompt_template.format(**skills) if skills else system_prompt_template
    return SystemMessage(content=content)


# Tope de vueltas al nodo de tools por turno. Es un CORTAFUEGOS ante modelos que
# entran en bucle llamando la misma tool (vicio conocido de Llama-3.3-70B): al
# alcanzarlo, el nodo ReAct invoca al LLM SIN tools para forzar una respuesta
# final en texto, en vez de dejar que siga pidiendo herramientas para siempre.
DEFAULT_MAX_TOOL_ITERATIONS = 8

_FORCE_ANSWER_NUDGE = (
    "Ya tienes suficiente información de las herramientas. Responde AHORA al "
    "usuario en lenguaje natural, SIN llamar más herramientas."
)


def _count_tool_iterations(messages: list) -> int:
    """Cuántas veces el LLM ya pidió tools en este turno (AIMessage con tool_calls)."""
    return sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)


async def baseReActAgent(
        llm: BaseChatModel,
        tools: List[BaseTool],
        AgentState: type[BaseReActState],
        system_prompt_template: str,
        max_tool_iterations: int = DEFAULT_MAX_TOOL_ITERATIONS,
) -> CompiledStateGraph:

    llm_with_tools = llm.bind_tools(tools=tools)
    tool_node = ToolNode(tools=tools, messages_key="messages")

    async def react_node(state: BaseReActState) -> BaseReActState:
        # System prompt fresco + historial (que ya vive en el estado vía add_messages).
        messages = [_build_system_message(state, system_prompt_template)] + list(state["messages"])

        if _count_tool_iterations(state["messages"]) >= max_tool_iterations:
            # Cortafuegos: forzamos respuesta final llamando al LLM base (sin tools).
            logger.info("max_tool_iterations alcanzado; forzando respuesta sin tools")
            response = await llm.ainvoke(messages + [SystemMessage(content=_FORCE_ANSWER_NUDGE)])
        else:
            response = await llm_with_tools.ainvoke(messages)

        logger.info(response.pretty_repr())
        # add_messages fusiona: devolvemos solo el mensaje nuevo.
        return {"messages": [response]}

    def should_continue(state: BaseReActState) -> Literal["tools", "__end__"]:
        last_message = state["messages"][-1]
        # Solo seguimos al nodo de tools si el LLM pidió tool_calls; si respondió
        # texto, el turno terminó.
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return END

    builder = StateGraph(AgentState)

    builder.add_node("react", react_node, retry_policy=retry_policy)
    builder.add_node("tools", tool_node, retry_policy=retry_policy)

    builder.add_edge(START, "react")
    builder.add_conditional_edges("react", should_continue, {"tools": "tools", END: END})
    builder.add_edge("tools", "react")

    return builder.compile()
