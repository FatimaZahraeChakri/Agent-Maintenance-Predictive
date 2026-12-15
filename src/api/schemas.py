"""Schémas Pydantic pour la validation des requêtes et réponses de l'API FastAPI."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


MachineType = Literal["L", "M", "H"]
DecisionType = Literal["approved", "rejected"]


class HealthResponse(BaseModel):
    """Réponse de vérification de l'état global du backend."""

    status: str
    database_dialect: str
    ml_models_loaded: bool


class MachineCreate(BaseModel):
    """Données d'enregistrement d'une machine industrielle."""

    machine_id: str = Field(..., min_length=2, max_length=50, examples=["M-204"])
    machine_type: MachineType = Field(..., examples=["L"])
    location: str = Field(default="Atelier Principal", max_length=120)


class MachineResponse(BaseModel):
    """Représentation d'une machine enregistrée en base."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    machine_id: str
    machine_type: str
    location: str
    created_at: datetime


class SensorInput(BaseModel):
    """Mesures capteurs envoyées à l'API pour analyse prédictive et diagnostic."""

    machine_id: str = Field(..., min_length=2, max_length=50, examples=["M-204"])
    machine_type: MachineType = Field(..., examples=["L"])
    location: Optional[str] = Field(default="Atelier Principal", max_length=120)
    air_temperature: float = Field(..., gt=200.0, lt=450.0, examples=[303.0])
    process_temperature: float = Field(..., gt=200.0, lt=500.0, examples=[311.0])
    rotational_speed: int = Field(..., gt=0, lt=10000, examples=[1300])
    torque: float = Field(..., ge=0.0, lt=500.0, examples=[62.0])
    tool_wear: int = Field(..., ge=0, lt=1000, examples=[195])


class WorkOrderResponse(BaseModel):
    """Représentation d'un ordre de travail sauvegardé en base."""

    model_config = ConfigDict(from_attributes=True)

    work_order_id: str
    machine_id: str
    prediction_id: int
    thread_id: Optional[str] = None
    priority: str
    suspected_failure_modes: List[str]
    recommended_action: str
    status: str
    operator_comment: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class PredictionRecordResponse(BaseModel):
    """Enregistrement complet d'une prédiction et du diagnostic associé."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    machine_id: str
    machine_type: str
    air_temperature: float
    process_temperature: float
    rotational_speed: int
    torque: float
    tool_wear: int
    temp_diff_k: float
    power_w: float
    wear_torque_min_nm: float
    is_failure_predicted: bool
    failure_probability: float
    is_anomaly_detected: bool
    anomaly_score: float
    severity: str
    suspected_modes: List[str]
    diagnostic_findings: List[str]
    interpretation_source: str
    diagnosis_summary: str
    recommendations: List[str]
    thread_id: str
    created_at: datetime


class DiagnosisResponse(BaseModel):
    """Réponse complète renvoyée après exécution de l'agent sur une mesure capteur."""

    machine_id: str
    prediction_id: int
    thread_id: str
    ml_prediction: Dict[str, Any]
    severity: str
    suspected_modes: List[str]
    diagnostic_findings: List[str]
    interpretation_source: str
    diagnosis_summary: str
    recommendations: List[str]
    awaiting_human_approval: bool
    work_order: Optional[WorkOrderResponse] = None


class WorkOrderDecisionRequest(BaseModel):
    """Décision humaine soumise pour valider ou rejeter un ordre de travail."""

    decision: DecisionType
    comment: str = Field(default="", max_length=500)
