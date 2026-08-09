
from typing import List, Literal, Optional, TypedDict, Union

from langchain_core.messages import AIMessage, ToolMessage
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from langgraph.graph.state import CompiledStateGraph

from src.db import carenova_models as models
from src.logging_config import get_logger
from .graphs.baseState import BaseSkillState

from .utils import (
    AiMessageJSON,
    ToolMessageJSON,
    set_json_to_langchain_format,
    set_langchain_format_to_json,
)

logger = get_logger(module_name="run_chat", DIR="Luzdary")


class RunAgentResponse(TypedDict):
    messages : List[Union[AiMessageJSON, ToolMessageJSON]]


async def run_agent(
    session: AsyncSession,
    agent: CompiledStateGraph,
    llm_model: str,
    user_id: int,
    chat_id: int,
    human_message: str,
    skills_initial_state : BaseSkillState | None
) -> RunAgentResponse:    
    logger.info(f"run_agent")
    # Toda la operación va en una sola transacción protegida por un advisory lock
    # por chat_id; al cerrar la transacción (commit/rollback) el lock se libera solo.
    async with session.begin():
        await session.execute(
            text("SELECT pg_advisory_xact_lock(:k)"), {"k": chat_id}
        )
        # 1. Guardar el mensaje del usuario y hacerlo visible al resto de la transacción.
        human_record = models.CareNovaMessages(
            chat_id=chat_id,
            user_id=user_id,
            role=models.MessageRole.HUMAN,
            message={"role": "Human", "content": human_message},
        )
        session.add(human_record)
        await session.flush()


        # 2. Recuperar el historial completo (incluye el mensaje recién guardado).
        history_result = await session.execute(
            select(models.CareNovaMessages)
            .where(
                models.CareNovaMessages.chat_id == chat_id,
                models.CareNovaMessages.user_id == user_id,
            )
            .order_by(models.CareNovaMessages.id)
        )
        history_records = history_result.scalars().all()
        logger.info("hay %s mensajes en el historial", len(history_records))
        messages = set_json_to_langchain_format([r.message for r in history_records])

        # Recuperamos los states del grafo, en este caso el state skills (en este caso cada skill podría ser algo que el agente decide editar dinamicamente.)
        carenova_state_result = await session.execute(
            select(models.CareNovaStates).where(
                models.CareNovaStates.user_id == user_id,
                models.CareNovaStates.chat_id == chat_id
            )
        )
        state_record = carenova_state_result.scalar_one_or_none()
        # Si state_record es None significa que para el registro user_id, chat_id la tabla carenova_states esta vacia, es decir, se empiza una conversación
        if not state_record:
            skills = skills_initial_state
            pass
        else:
            skills = state_record.skills 
        

        current_state = {
            "messages":messages,
            "skills":skills
        }
        # 4 ahora que tenemos messages y el state skills es hora de invocar a el grafo
        logger.info("invokando a el agente")
        try:
            agent_response = await agent.ainvoke(current_state)
        except Exception as e:
            logger.error(f"{e}")
            raise e
        logger.info("agente invocado con exito")


        # 5. Percistir el state skill (upsert: actualizar si ya existía la fila,
        #    insertar si es la primera vez de este user_id/chat_id).
        new_skills = agent_response.get("skills")
        if state_record is not None:
            state_record.skills = new_skills
        else:
            session.add(
                models.CareNovaStates(
                    user_id=user_id,
                    chat_id=chat_id,
                    skills=new_skills,
                )
            )


        # 6. Persistir los mensajes nuevos generados durante este turno.
        #    Son todo lo que viene después del historial de entrada.
        new_messages = list(agent_response["messages"])[len(messages):]


        logger.info("persistiendo %s mensajes nuevos chat_id=%s", len(new_messages), chat_id)
        for msg in new_messages:
            if isinstance(msg, AIMessage):
                role = models.MessageRole.AI
            elif isinstance(msg, ToolMessage):
                role = models.MessageRole.TOOL
            else:
                continue

            msg_json = set_langchain_format_to_json([msg])[0]
            session.add(
                models.CareNovaMessages(
                    chat_id=chat_id,
                    user_id=user_id,
                    role=role,
                    message=msg_json,
                    model_name=llm_model
                )
            )

        #  Percistimos los mensajes y el skill state
        await session.flush()

    return {
        "messages":set_langchain_format_to_json(new_messages)
    }



