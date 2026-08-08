from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

# Reutilizamos la MISMA base/metadata que carenova_models para que estas tablas
# se creen junto con las demás en `python -m src.db.database` (create_all) y las
# FK vivan en la misma metadata.
from src.db.carenova_models import CareNovaBase


# ===========================================================================
# Datos estructurados de pacientes (los cuatro .xlsx del dataset).
#
# Relaciones (paciente_id une todo):
#   Patient 1—1 PatientDemographic
#   Patient 1—1 PatientClinical
#   Patient 1—* Trajectory        (4 por paciente, una por día postop)
#   Patient 1—* ConversationTurn
#   Trajectory 1—* ConversationTurn   (join: caso_id == "caso_" + trayectoria_id)
#
# Los campos categóricos (hablante, capa, label_ground_truth, arquetipo, ...)
# se guardan como String, no como Enum: los valores provienen de datos generados
# y conviene no atarlos a un CHECK rígido durante el concurso.
# ===========================================================================


class Patient(CareNovaBase):
    """Ancla de paciente: hace de `paciente_id` una clave foránea real en todo."""

    __tablename__ = "postoperatorio_patients"

    paciente_id = Column(String(64), primary_key=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())

    demographic = relationship(
        "PatientDemographic", back_populates="patient",
        cascade="all, delete-orphan", uselist=False,
    )
    clinical = relationship(
        "PatientClinical", back_populates="patient",
        cascade="all, delete-orphan", uselist=False,
    )
    trajectories = relationship(
        "Trajectory", back_populates="patient", cascade="all, delete-orphan"
    )
    conversation_turns = relationship(
        "ConversationTurn", back_populates="patient", cascade="all, delete-orphan"
    )


class PatientDemographic(CareNovaBase):
    """perfiles_pacientes_co.xlsx — perfil demográfico (1:1 con el paciente)."""

    __tablename__ = "postoperatorio_patient_demographics"

    paciente_id = Column(
        String(64),
        ForeignKey("postoperatorio_patients.paciente_id", ondelete="CASCADE"),
        primary_key=True,
    )
    nombre_completo = Column(String(255))
    direccion = Column(Text)
    ciudad = Column(String(128))
    departamento = Column(String(128))
    documento_cc = Column(BigInteger)
    eps = Column(String(128))
    source_country = Column(String(64))
    adapted_country = Column(String(64))
    adaptation_fields = Column(JSONB)   # array JSON en el .xlsx
    adaptation_ts = Column(DateTime)

    patient = relationship("Patient", back_populates="demographic")


class PatientClinical(CareNovaBase):
    """perfiles_clinicos_pacientes_silver_contest.xlsx — perfil clínico (1:1)."""

    __tablename__ = "postoperatorio_patient_clinical"

    paciente_id = Column(
        String(64),
        ForeignKey("postoperatorio_patients.paciente_id", ondelete="CASCADE"),
        primary_key=True,
    )
    bundle_id = Column(String(128))
    synthea_runtime = Column(String(64))
    modulo_synthea = Column(String(128))
    procedimiento = Column(String(128), index=True)
    fecha_cirugia = Column(DateTime)
    edad = Column(Integer)
    genero = Column(String(16))
    comorbilidades = Column(JSONB)   # array JSON en el .xlsx
    complicacion_encounter = Column(Boolean)
    generado_ts = Column(DateTime)

    patient = relationship("Patient", back_populates="clinical")


class Trajectory(CareNovaBase):
    """trayectorias_postop_silver.xlsx — 4 por paciente (una por día postop)."""

    __tablename__ = "postoperatorio_trajectories"

    trayectoria_id = Column(String(128), primary_key=True)
    paciente_id = Column(
        String(64),
        ForeignKey("postoperatorio_patients.paciente_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dia_postop = Column(Integer, nullable=False)
    arquetipo_trayectoria = Column(String(64), index=True)
    dolor_nrs = Column(Integer)
    fiebre_c = Column(Float)
    movilidad = Column(String(64))
    herida = Column(String(64))
    apetito = Column(String(64))
    sueno = Column(String(64))
    seed = Column(Integer)
    generado_ts = Column(DateTime)

    patient = relationship("Patient", back_populates="trajectories")
    conversation_turns = relationship(
        "ConversationTurn", back_populates="trajectory"
    )

    __table_args__ = (
        UniqueConstraint("paciente_id", "dia_postop", name="uq_trajectory_patient_day"),
    )


class ConversationTurn(CareNovaBase):
    """dataset_final.xlsx — un turno de conversación (paciente/agente/tercero).

    `caso_id` = "caso_" + `trayectoria_id`; guardamos `trayectoria_id` derivado
    como FK a la trayectoria para poder unir directamente.
    """

    __tablename__ = "postoperatorio_conversation_turns"

    dialogo_id = Column(String(128), primary_key=True)
    caso_id = Column(String(128), nullable=False, index=True)
    trayectoria_id = Column(
        String(128),
        ForeignKey("postoperatorio_trajectories.trayectoria_id", ondelete="CASCADE"),
        index=True,
    )
    paciente_id = Column(
        String(64),
        ForeignKey("postoperatorio_patients.paciente_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dia_postop = Column(Integer)
    turno_idx = Column(Integer)
    hablante = Column(String(32))            # agente / paciente / tercero
    texto = Column(Text)
    label_ground_truth = Column(String(32))  # verde / amarillo / rojo
    estilo_paciente = Column(String(64))
    modelo_paciente = Column(String(128))
    modelo_agente = Column(String(128))
    capa = Column(String(32))                # capa1_limpia / capa2_ruidosa
    generado_ts = Column(DateTime)

    patient = relationship("Patient", back_populates="conversation_turns")
    trajectory = relationship("Trajectory", back_populates="conversation_turns")

    __table_args__ = (
        UniqueConstraint("caso_id", "turno_idx", "capa", name="uq_turn_caso_idx_capa"),
    )
