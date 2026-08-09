from typing import TypedDict, List, Dict
from langchain_core.messages import BaseMessage

class BaseReActState(TypedDict):
    messages : List[BaseMessage]
    skills : Dict[str, str]

    user_id : int
    chat_id : int


class BaseSkillState(TypedDict):
    """
    el estado skills usualmente es el placeholder que se deja en el systemprompt como key y su valor es algo que se inyecta a travez de una tool:
    
    skills = {
        skill_place_holder : "hint usa la tool para tener mas contexto de ..."
    }
    """
    skill_place_holder : str 
