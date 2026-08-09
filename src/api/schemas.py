"""Schemas compartidos de la API de agentes."""

from __future__ import annotations

from typing import Any, List, Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Petición a un subagente. La emite el agente principal (como si fuera humano)."""

    query: str = Field(description="Consulta en lenguaje natural para el subagente.")
    chat_id: Optional[int] = Field(
        default=None,
        description=(
            "Chat existente main<->subagente para continuar la conversación. Si se "
            "omite, se crea uno nuevo y se devuelve en la respuesta para reutilizarlo."
        ),
    )


class AskResponse(BaseModel):
    answer: str = Field(description="Respuesta final del subagente (texto).")
    chat_id: int = Field(description="Chat donde quedó persistido el intercambio.")
    messages: List[Any] = Field(
        description="Mensajes nuevos del turno (AI/Tool) en formato JSON, para trazabilidad."
    )
