"""Generación de resúmenes de nodos con conteo de tokens.

Aísla la parte de LLM del script `summarize_nodes.py`. Elige el proveedor por el
nombre del modelo (`conf.PAGEINDEX_MODEL`), usando los clientes langchain que ya
usa CareNova, y devuelve el resumen junto con los tokens de entrada/salida.

El conteo de tokens sale de `AIMessage.usage_metadata`, que langchain normaliza
igual para OpenAI/vLLM, Gemini y Groq. Si el proveedor no lo reporta, cae a
`response_metadata['token_usage']`; si tampoco, quedan en None (columnas nullable).
"""

from __future__ import annotations

from . import conf

# Prompt de resumen: pide una descripción concisa en el MISMO idioma del texto
# (los documentos de CareNova están en español).
SUMMARY_PROMPT = (
    "Eres un asistente que resume secciones de documentos. Resume de forma "
    "concisa (2-4 frases) los puntos principales de la siguiente sección, en el "
    "mismo idioma del texto. Devuelve solo el resumen, sin texto adicional.\n\n"
    "Sección:\n{text}"
)

# Prompt de rollup a nivel DOCUMENTO: recibe el esquema del documento (títulos de
# sección + su resumen) y produce un resumen global del documento completo.
DOC_ROLLUP_PROMPT = (
    "Eres un asistente que resume documentos médicos. A continuación tienes el "
    "esquema (tabla de contenidos) de un documento con el resumen de cada "
    "sección. Redacta un resumen global conciso (4-8 frases) del documento "
    "completo, en el mismo idioma, que capture de qué trata y sus puntos clave. "
    "Devuelve solo el resumen, sin texto adicional.\n\n"
    "Documento: {title}\n\nSecciones:\n{body}"
)

# Prompt de rollup a nivel COLECCIÓN: recibe los documentos de la colección (nombre
# + su resumen) y produce un resumen del conjunto (un padecimiento/tema).
COLLECTION_ROLLUP_PROMPT = (
    "Eres un asistente que resume colecciones de documentos médicos sobre un "
    "mismo padecimiento o tema. A continuación tienes los documentos de la "
    "colección con el resumen de cada uno. Redacta un resumen conciso (4-8 "
    "frases) de la colección: qué tema cubre y qué aportan sus documentos en "
    "conjunto, en el mismo idioma. Devuelve solo el resumen, sin texto "
    "adicional.\n\nColección: {name}\n\nDocumentos:\n{body}"
)


def _split_model(model: str) -> tuple[str, str]:
    """('gemini/gemini-2.5-flash') -> ('gemini', 'gemini-2.5-flash').

    Sin prefijo -> proveedor 'vllm' (endpoint compatible con OpenAI).
    """
    if "/" in model:
        provider, name = model.split("/", 1)
        return provider.lower(), name
    return "vllm", model


def get_summary_llm():
    """Devuelve el chat model de langchain según `conf.PAGEINDEX_MODEL`.

    Instáncialo una vez y reúsalo para todos los nodos.
    """
    provider, name = _split_model(conf.PAGEINDEX_MODEL)

    if provider in ("vllm", "openai"):
        from langchain_openai import ChatOpenAI

        # vLLM (sin prefijo): apuntar al servidor del equipo. 'openai/...' real
        # usaría el endpoint por defecto (OPENAI_BASE_URL / OPENAI_API_KEY).
        kwargs = dict(
            model=name,
            temperature=conf.SUMMARY_TEMPERATURE,
            max_tokens=conf.SUMMARY_MAX_TOKENS,
        )
        if provider == "vllm":
            kwargs.update(base_url=conf.VLLM_BASE_URL, api_key="EMPTY")
        return ChatOpenAI(**kwargs)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        # Lee GOOGLE_API_KEY del entorno (ya lo carga src.settings).
        return ChatGoogleGenerativeAI(
            model=name,
            temperature=conf.SUMMARY_TEMPERATURE,
            max_output_tokens=conf.SUMMARY_MAX_TOKENS,
        )

    if provider == "groq":
        from langchain_groq import ChatGroq

        # Lee GROQ_API_KEY del entorno.
        return ChatGroq(
            model=name,
            temperature=conf.SUMMARY_TEMPERATURE,
            max_tokens=conf.SUMMARY_MAX_TOKENS,
        )

    raise ValueError(
        f"Proveedor no soportado en PAGEINDEX_MODEL={conf.PAGEINDEX_MODEL!r}. "
        "Usa 'gemma-4-26b' (vLLM), 'gemini/<model>' o 'groq/<model>'."
    )


def _extract_usage(message) -> tuple[int | None, int | None]:
    """Saca (input_tokens, output_tokens) de un AIMessage de langchain."""
    usage = getattr(message, "usage_metadata", None)
    if usage:
        return usage.get("input_tokens"), usage.get("output_tokens")
    # Fallback: formato crudo del proveedor.
    tu = (getattr(message, "response_metadata", None) or {}).get("token_usage", {})
    return tu.get("prompt_tokens"), tu.get("completion_tokens")


async def summarize_prompt(llm, prompt: str) -> tuple[str, int | None, int | None]:
    """Invoca el LLM con un prompt YA formado. Devuelve (texto, in_tok, out_tok).

    Base común de todos los resúmenes (nodo, documento, colección): cada quien
    formatea su propia plantilla y delega aquí la llamada + conteo de tokens.
    """
    message = await llm.ainvoke(prompt)
    text = (message.content or "").strip()
    in_tok, out_tok = _extract_usage(message)
    return text, in_tok, out_tok


async def summarize(llm, content: str) -> tuple[str, int | None, int | None]:
    """Genera el resumen de una sección (`content`). (texto, input_tokens, output_tokens)."""
    return await summarize_prompt(llm, SUMMARY_PROMPT.format(text=content))
