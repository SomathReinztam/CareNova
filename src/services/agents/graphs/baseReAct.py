from typing import List, Literal
from .baseState import BaseReActState

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.types import RetryPolicy
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

from langgraph.prebuilt import ToolNode
from langgraph.graph.state import CompiledStateGraph
from langgraph.graph import StateGraph, START, END

from src.logging_config import get_logger

logger = get_logger(module_name="baseReAct", DIR="agent")

retry_policy = RetryPolicy(
    max_attempts=3,          # Número total de intentos (primer intento + 2 reintentos)
    initial_interval=1.0,    # Segundos antes del primer reintento
    backoff_factor=2.0       # Multiplicador del intervalo entre reintentos
)


def format_skill_at_systemprompt(state : BaseReActState, sytem_prompt_template : str):
    skills = state.get("skills", None)
    if not skills:
        return sytem_prompt_template
    system_prompt = sytem_prompt_template.format(**skills)
    return SystemMessage(content=system_prompt)


async def baseReActAgent(
        llm : BaseChatModel, 
        tools : List[BaseTool],
        AgentState : BaseReActState,
        sytem_prompt_template : str
) -> CompiledStateGraph:


    tool_node_invoker = ToolNode(tools=tools, messages_key="messages")
    llm_with_tools = llm.bind_tools(tools=tools)



    def set_system_message(state : BaseReActState) -> BaseReActState:
        messages = state.get("messages")
        sys_msg = format_skill_at_systemprompt(state=state, sytem_prompt_template=sytem_prompt_template)
        new_messages = [sys_msg] + messages
        return {"messages":new_messages}



    async def ReAct_node(state : BaseReActState) -> BaseReActState:
        messages = state.get("messages")
        human_message : HumanMessage = messages[-1]
        logger.info(human_message.pretty_repr())
        try:
            ai_messages = await llm_with_tools.ainvoke(messages)
            logger.info(ai_messages.pretty_repr())
            messages.append(ai_messages)
            return {"messages":messages}
        except Exception as e:
            logger.error(f"{e}")
            raise e


    async def tool_node_wrpaer(state : BaseReActState) -> BaseReActState:
        try:
            messages = state.get("messages")
            skills = state.get("skills")
            tool_responses_dict = tool_node_invoker.ainvoke(state)
            for msg in tool_responses_dict["messages"]:
                msg : ToolMessage
                logger.info(f"{msg.pretty_repr()}")
                messages.append(msg)
            if not skills:
                return messages
            sys_msg = format_skill_at_systemprompt(state=state, sytem_prompt_template=sytem_prompt_template)
            new_messages = [sys_msg] + messages
            return {"messages":new_messages}
        except Exception as e:
            logger.error(f"{e}")
            raise e


    def shoud_end(state : BaseReActState) -> Literal["tool_node_wrpaer", END]: # type: ignore
        last_message : AIMessage = state.get("messages")[-1]
        if last_message:
            return "tool_node_wrpaer"
        return END
        
    
    builder = StateGraph(AgentState)

    builder.add_node("ReAct_node", ReAct_node)
    builder.add_node("tool_node_wrpaer", tool_node_wrpaer)
    builder.add_node("set_system_message", set_system_message)

    builder.add_edge(START, "set_system_message")
    builder.add_edge("set_system_message", "ReAct_node")
    builder.add_conditional_edges("ReAct_node", shoud_end)
    builder.add_edge("tool_node_wrpaer", "ReAct_node")

    return builder.compile()



