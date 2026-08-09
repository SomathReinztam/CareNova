"""Fábrica del chat model del agente (LangChain), con proveedor por prefijo.

El identificador de modelo (env `AGENT_MODEL`) sigue el mismo formato "provider/model"
que usa PageIndex/summarizer.py, para no tener dos convenciones distintas:

  - "groq/<model>"    -> Groq          (lee GROQ_API_KEY del entorno)
  - "gemini/<model>"  -> Google Gemini (lee GOOGLE_API_KEY del entorno)

IMPORTANTE (compuerta G3 del reto): el LLM que razona en el agente DEBE ser uno de
los permitidos — Llama 3.1 70B (Groq), Gemini 1.5 Flash, Llama 3.2 (1B/3B) o
Phi-3.5 Mini. El default es Groq Llama 70B por su baja latencia, clave para voz.
Los embeddings NO están restringidos y viven en el pipeline de datos, no aquí.
"""

from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel

# Groq retiró "llama-3.1-70b-versatile"; el id vigente para el Llama 70B es
# "llama-3.3-70b-versatile" (mismo tamaño, sigue dentro de lo permitido por el
# reto). Sobreescribible con AGENT_MODEL en el .env.
DEFAULT_AGENT_MODEL = os.getenv("AGENT_MODEL", "groq/llama-3.3-70b-versatile")

# Temperatura baja por defecto: contexto clínico, se prioriza fidelidad sobre
# creatividad. Sobreescribible por llamada.
DEFAULT_TEMPERATURE = float(os.getenv("AGENT_TEMPERATURE", "0"))


def _split_model(model_str: str) -> tuple[str, str]:
    """'groq/llama-3.1-70b' -> ('groq', 'llama-3.1-70b'). Sin prefijo -> groq."""
    if "/" in model_str:
        provider, name = model_str.split("/", 1)
        return provider.strip().lower(), name.strip()
    return "groq", model_str.strip()


def get_agent_llm(
    model_str: str | None = None,
    temperature: float | None = None,
    **kwargs,
) -> BaseChatModel:
    """Devuelve el chat model de LangChain según `model_str` (o AGENT_MODEL).

    Instáncialo una vez por agente y reúsalo entre turnos.
    """
    model_str = model_str or DEFAULT_AGENT_MODEL
    temperature = DEFAULT_TEMPERATURE if temperature is None else temperature
    provider, name = _split_model(model_str)

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=name, temperature=temperature, **kwargs)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=name, temperature=temperature, **kwargs)

    raise ValueError(
        f"Proveedor no soportado en model_str={model_str!r}. "
        "Usa 'groq/<model>' o 'gemini/<model>' (modelos permitidos por el reto)."
    )
