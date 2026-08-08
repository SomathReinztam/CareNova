from sqlalchemy.ext.asyncio.engine import AsyncEngine
from sqlalchemy.engine import Engine
from src.db import carenova_models as cm
# Import necesario aunque no se use directamente: registra las tablas de
# pacientes (postoperatorio_*) en la metadata compartida de CareNovaBase para
# que create_all las cree también.
from src.db import postoperatorio_models as pm  # noqa: F401
from src import settings

DB_CONN_STRING = f"postgresql+psycopg2://{settings.DB_USER}:{settings.DB_PASS}@{settings.DB_HOST}:{settings.DB_PORT}/{settings.DB_NAME}"


def create_carenova_models(engine : Engine):
    cm.CareNovaBase.metadata.create_all(engine)


if __name__ == "__main__":
    from sqlalchemy import create_engine
    engine = create_engine(DB_CONN_STRING)
    create_carenova_models(engine)



