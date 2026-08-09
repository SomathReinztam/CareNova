"""Bootstrap de identidades del agente en la tabla carenova_users.

Modelo de comunicación entre agentes: el agente principal (main) es un registro
de carenova_users con user_type=MAINAGENT y le habla a los subagentes EXACTAMENTE
como un humano le habla al main por el puerto 8000. Es decir, cuando el main
consulta a un subagente (8001/8002/8003), run_agent persiste ese intercambio con
user_id = id del MAINAGENT y un chat_id propio de esa conversación main<->subagente.

Así los subagentes también quedan "con persistencia": su historial vive en
carenova_messages igual que el del usuario humano.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db import carenova_models as models

# Identidad estable del agente principal como "usuario" frente a los subagentes.
MAIN_AGENT_EMAIL = "main_agent@carenova.local"
MAIN_AGENT_USERNAME = "main_agent"


async def get_or_create_main_agent_user(session: AsyncSession) -> int:
    """Devuelve el id del usuario MAINAGENT, creándolo la primera vez.

    Debe llamarse dentro de una transacción (p. ej. `async with session.begin()`).
    """
    row = (
        await session.execute(
            select(models.CareNovaUsers).where(
                models.CareNovaUsers.user_type == models.UserType.MAINAGENT
            )
        )
    ).scalars().first()
    if row is not None:
        return row.id

    user = models.CareNovaUsers(
        email=MAIN_AGENT_EMAIL,
        user_name=MAIN_AGENT_USERNAME,
        user_type=models.UserType.MAINAGENT,
    )
    session.add(user)
    await session.flush()  # asigna user.id sin cerrar la transacción
    return user.id


async def create_chat(session: AsyncSession, user_id: int) -> int:
    """Crea un chat nuevo para `user_id` y devuelve su id.

    Debe llamarse dentro de una transacción.
    """
    chat = models.CareNovaChats(user_id=user_id)
    session.add(chat)
    await session.flush()
    return chat.id
