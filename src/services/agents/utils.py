"""Conversión entre el formato de mensajes de LangChain y el JSON persistido en la DB.

Copiado tal cual desde la v1 para que el servicio v2 sea self-contained y no dependa
de rutas de la versión anterior.
"""

from typing import Any, Dict, List, Optional, TypedDict, Union

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.messages.ai import UsageMetadata


class AiMessageJSON(TypedDict):
    content: Union[str, List[Union[str, dict]]]
    tool_calls: List[ToolCall]
    usage_metadata: Optional[UsageMetadata]
    role: str


class ToolMessageJSON(TypedDict):
    content: Any
    tool_call_id: str
    name: Optional[str]
    role: str


class HumanMessageJSON(TypedDict):
    content: str
    role: str


class SystemMessageJSON(TypedDict):
    content: str
    role: str


def set_langchain_format_to_json(
    messages: List[BaseMessage],
) -> List[Union[AiMessageJSON, ToolMessageJSON, HumanMessageJSON, SystemMessageJSON]]:
    response = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            content = msg.content
            tool_calls = [
                {
                    "name": x["name"],
                    "args": x["args"],
                    "id": x["id"],
                    "type": x["type"],
                }
                for x in (msg.tool_calls or [])
            ]
            usage_metadata = msg.usage_metadata
            data = {
                "content": content,
                "tool_calls": tool_calls,
                "usage_metadata": usage_metadata,
                "role": "Ai",
            }
            response.append(data)
        elif isinstance(msg, ToolMessage):
            data = {
                "content": msg.content,
                "tool_call_id": msg.tool_call_id,
                "name": msg.name,
                "role": "Tool",
            }
            response.append(data)
        elif isinstance(msg, HumanMessage):
            response.append({"content": msg.content, "role": "Human"})
        elif isinstance(msg, SystemMessage):
            response.append({"content": msg.content, "role": "System"})

    return response


def set_json_to_langchain_format(record: List[Dict[str, Any]]) -> List[BaseMessage]:
    response = []
    for msg in record:
        role = msg.get("role")
        if role == "System":
            response.append(SystemMessage(content=msg.get("content")))
        elif role == "Human":
            response.append(HumanMessage(content=msg.get("content")))
        elif role == "Ai":
            langchain_tool_calls = [
                ToolCall(
                    name=y["name"],
                    args=y["args"],
                    id=y["id"],
                    type=y["type"],
                )
                for y in (msg.get("tool_calls") or [])
            ]
            response.append(
                AIMessage(
                    content=msg.get("content"),
                    tool_calls=langchain_tool_calls,
                    usage_metadata=msg.get("usage_metadata"),
                )
            )
        elif role == "Tool":
            response.append(
                ToolMessage(
                    content=msg.get("content"),
                    tool_call_id=msg.get("tool_call_id"),
                    name=msg.get("name"),
                )
            )
        else:
            print(f"el siguiente json no se pudo clasificar: \n {msg}")

    return response



