from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src import settings 

# pool_pre_ping evita usar conexiones muertas tras periodos de inactividad.
engine = create_async_engine(
    settings.CARENOVA_DB_CONN_STR,
    pool_pre_ping=True,
)

# expire_on_commit=False: tras commit los objetos siguen accesibles sin un round-trip
# adicional a la DB (importante en async para no disparar I/O implícito).
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    expire_on_commit=False,
    class_=AsyncSession,
)
