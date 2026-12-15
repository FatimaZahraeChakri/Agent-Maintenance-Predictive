"""Modèles relationnels SQLAlchemy : Machines, Prédictions et Ordres de travail."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.database import Base


def _utc_now() -> datetime:
    """Retourne l'horodatage UTC courant."""
    return datetime.now(timezone.utc)


class Machine(Base):
    """Référentiel des machines industrielles surveillées."""

    __tablename__ = "machines"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(String(50), unique=True, index=True, nullable=False)
    machine_type: Mapped[str] = mapped_column(String(5), nullable=False)
    location: Mapped[str] = mapped_column(String(120), default="Atelier Principal", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    predictions: Mapped[List[SensorPrediction]] = relationship(
        back_populates="machine", cascade="all, delete-orphan"
    )
    work_orders: Mapped[List[WorkOrder]] = relationship(
        back_populates="machine", cascade="all, delete-orphan"
    )


class SensorPrediction(Base):
    """Historique des mesures capteurs, prédictions ML et diagnostics de l'agent IA."""

    __tablename__ = "sensor_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(
        String(50), ForeignKey("machines.machine_id"), index=True, nullable=False
    )
    machine_type: Mapped[str] = mapped_column(String(5), nullable=False)
    air_temperature: Mapped[float] = mapped_column(Float, nullable=False)
    process_temperature: Mapped[float] = mapped_column(Float, nullable=False)
    rotational_speed: Mapped[int] = mapped_column(Integer, nullable=False)
    torque: Mapped[float] = mapped_column(Float, nullable=False)
    tool_wear: Mapped[int] = mapped_column(Integer, nullable=False)

    temp_diff_k: Mapped[float] = mapped_column(Float, nullable=False)
    power_w: Mapped[float] = mapped_column(Float, nullable=False)
    wear_torque_min_nm: Mapped[float] = mapped_column(Float, nullable=False)

    is_failure_predicted: Mapped[bool] = mapped_column(Boolean, nullable=False)
    failure_probability: Mapped[float] = mapped_column(Float, nullable=False)
    is_anomaly_detected: Mapped[bool] = mapped_column(Boolean, nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)

    severity: Mapped[str] = mapped_column(String(20), index=True, nullable=False)
    suspected_modes: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    diagnostic_findings: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    interpretation_source: Mapped[str] = mapped_column(String(80), nullable=False)
    diagnosis_summary: Mapped[str] = mapped_column(Text, nullable=False)
    recommendations: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    thread_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    machine: Mapped[Machine] = relationship(back_populates="predictions")
    work_order: Mapped[Optional[WorkOrder]] = relationship(
        back_populates="prediction", uselist=False
    )


class WorkOrder(Base):
    """Ordres de travail de maintenance générés et soumis à validation humaine."""

    __tablename__ = "work_orders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    work_order_id: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    machine_id: Mapped[str] = mapped_column(
        String(50), ForeignKey("machines.machine_id"), index=True, nullable=False
    )
    prediction_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sensor_predictions.id"), nullable=False
    )
    thread_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    priority: Mapped[str] = mapped_column(String(32), nullable=False)
    suspected_failure_modes: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    recommended_action: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), index=True, default="PENDING_APPROVAL")
    operator_comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now
    )

    machine: Mapped[Machine] = relationship(back_populates="work_orders")
    prediction: Mapped[SensorPrediction] = relationship(back_populates="work_order")
