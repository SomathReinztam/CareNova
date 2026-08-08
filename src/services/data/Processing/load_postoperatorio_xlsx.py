"""Carga los cuatro .xlsx del dataset postoperatorio a Postgres.

Lee cada archivo (hoja 'result') y hace upsert a su tabla `postoperatorio_*`,
en orden de dependencias para respetar las claves foráneas:

    Patient (ancla)  ->  Demographic / Clinical / Trajectory  ->  ConversationTurn

Relaciones (paciente_id une todo):
    - perfiles_pacientes_co.xlsx                 -> PatientDemographic (1:1)
    - perfiles_clinicos_pacientes_silver_contest -> PatientClinical    (1:1)
    - trayectorias_postop_silver.xlsx            -> Trajectory   (4 por paciente)
    - dataset_final.xlsx                         -> ConversationTurn
      (join: caso_id == "caso_" + trayectoria_id -> se deriva trayectoria_id)

Idempotente: usa INSERT ... ON CONFLICT para refrescar filas existentes por PK,
así re-ejecutarlo actualiza en vez de duplicar.

Uso:
    python3 -m src.services.data.Processing.load_postoperatorio_xlsx
    python3 -m src.services.data.Processing.load_postoperatorio_xlsx /ruta/al/dataset
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src import settings
from src.db import carenova_models as cm  # define CareNovaBase.metadata
from src.db import postoperatorio_models as pm
from src.db.database import DB_CONN_STRING
from src.logging_config import get_logger

logger = get_logger(module_name="load_postop_xlsx", DIR="Ingesta")

# openpyxl avisa cuando el .xlsx no trae estilo por defecto; es inofensivo.
warnings.filterwarnings("ignore", message="Workbook contains no default style")

# Por defecto: <repo>/../ParticipantArtifacts/dataset
DEFAULT_DATASET_DIR = settings.ROOT.parent / "ParticipantArtifacts" / "dataset"

# archivo -> (modelo, columnas JSON que vienen como string en el .xlsx)
FILES = {
    "perfiles_pacientes_co.xlsx": (pm.PatientDemographic, ("adaptation_fields",)),
    "perfiles_clinicos_pacientes_silver_contest.xlsx": (pm.PatientClinical, ("comorbilidades",)),
    "trayectorias_postop_silver.xlsx": (pm.Trajectory, ()),
    "dataset_final.xlsx": (pm.ConversationTurn, ()),
}


def _clean(value):
    """Normaliza un valor de pandas a algo que psycopg entienda.

    NaN/NaT/None -> None; escalares numpy -> tipo nativo de Python.
    """
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass  # listas/arrays: no aplica isna escalar
    if isinstance(value, np.generic):
        return value.item()
    return value


def _records(df: pd.DataFrame, table, json_cols: tuple[str, ...]) -> list[dict]:
    """Convierte un DataFrame a filas dict, solo con columnas que existen en la tabla."""
    cols = [c.name for c in table.columns if c.name in df.columns]
    json_set = set(json_cols)
    rows = []
    for tup in df[cols].itertuples(index=False, name=None):
        row = {}
        for col, val in zip(cols, tup):
            val = _clean(val)
            if col in json_set and isinstance(val, str):
                try:
                    val = json.loads(val)
                except (ValueError, TypeError):
                    pass
            row[col] = val
        rows.append(row)
    return rows


def _upsert(conn, table, rows: list[dict], chunk: int = 1000) -> int:
    """INSERT ... ON CONFLICT por PK. Refresca las columnas (menos PK/created_at)."""
    if not rows:
        return 0
    pk = [c.name for c in table.primary_key.columns]
    updatable = [c.name for c in table.columns if c.name not in pk and c.name != "created_at"]
    for i in range(0, len(rows), chunk):
        batch = rows[i : i + chunk]
        stmt = pg_insert(table).values(batch)
        if updatable:
            stmt = stmt.on_conflict_do_update(
                index_elements=pk,
                set_={c: getattr(stmt.excluded, c) for c in updatable},
            )
        else:
            stmt = stmt.on_conflict_do_nothing(index_elements=pk)
        conn.execute(stmt)
    return len(rows)


def load_all(dataset_dir: Path) -> None:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"No existe el directorio del dataset: {dataset_dir}")

    # Leer los cuatro archivos.
    dfs = {}
    for fname in FILES:
        path = dataset_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Falta el archivo: {path}")
        dfs[fname] = pd.read_excel(path, sheet_name="result")
        logger.info(f"Leído {fname}: {dfs[fname].shape[0]} filas.")

    demo = dfs["perfiles_pacientes_co.xlsx"]
    clin = dfs["perfiles_clinicos_pacientes_silver_contest.xlsx"]
    tray = dfs["trayectorias_postop_silver.xlsx"]
    conv = dfs["dataset_final.xlsx"]

    # Derivar trayectoria_id de caso_id ("caso_" + trayectoria_id) para la FK.
    conv = conv.copy()
    conv["trayectoria_id"] = conv["caso_id"].astype(str).str.removeprefix("caso_")

    # Ancla Patient: unión de todos los paciente_id que aparecen.
    pac_ids = set()
    for df in (demo, clin, tray, conv):
        pac_ids |= set(df["paciente_id"].dropna().astype(str))
    patient_rows = [{"paciente_id": p} for p in sorted(pac_ids)]

    engine = create_engine(DB_CONN_STRING)
    # Asegura que existan las tablas (no-op si ya están).
    cm.CareNovaBase.metadata.create_all(engine)

    with engine.begin() as conn:
        n = _upsert(conn, pm.Patient.__table__, patient_rows)
        logger.info(f"patients: {n} ancla(s).")
        for fname, (model, json_cols) in FILES.items():
            df = conv if model is pm.ConversationTurn else dfs[fname]
            rows = _records(df, model.__table__, json_cols)
            n = _upsert(conn, model.__table__, rows)
            logger.info(f"{model.__tablename__}: {n} fila(s) upsert.")

    logger.info("Carga de .xlsx terminada.")


def main() -> None:
    dataset_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_DATASET_DIR
    logger.info(f"Cargando dataset postoperatorio desde: {dataset_dir}")
    load_all(dataset_dir)


if __name__ == "__main__":
    main()
