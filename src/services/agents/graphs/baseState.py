from typing import Annotated, Dict, List, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class BaseReActState(TypedDict):
    # `add_messages` como reducer: cada nodo devuelve SOLO los mensajes nuevos y
    # LangGraph los fusiona con el historial (asignando ids y deduplicando). Así
    # los nodos no tienen que rearmar la lista completa a mano.
    messages: Annotated[List[BaseMessage], add_messages]
    skills: Dict[str, str]

    user_id: int
    chat_id: int


class BaseSkillState(TypedDict):
    """
    el estado skills usualmente es el placeholder que se deja en el systemprompt como key y su valor es algo que se inyecta a travez de una tool:

    skills = {
        skill_place_holder : "hint usa la tool para tener mas contexto de ..."
    }
    """
    skill_place_holder : str
