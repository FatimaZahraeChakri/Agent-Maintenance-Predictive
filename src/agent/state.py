"""Définition de l'état partagé (State) de l'agent de maintenance prédictive."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, TypedDict


SeverityLevel = Literal["NORMAL", "SURVEILLANCE", "CRITIQUE"]
ApprovalStatus = Literal["NOT_REQUIRED", "PENDING_APPROVAL", "APPROVED", "REJECTED"]


class SensorReadings(TypedDict):
    """Mesures capteurs brutes d'une machine industrielle (format AI4I 2020)."""

    Type: str
    air_temperature: float
    process_temperature: float
    rotational_speed: int
    torque: float
    tool_wear: int


class MLPredictionResult(TypedDict):
    """Sorties numériques produites par les modèles Machine Learning (Phase 4)."""

    is_failure_predicted: bool
    failure_probability: float
    is_anomaly_detected: bool
    anomaly_score: float
    temp_diff_k: float
    power_w: float
    wear_torque_min_nm: float


class WorkOrder(TypedDict):
    """Ordre de travail de maintenance simulé."""

    work_order_id: str
    machine_id: str
    priority: str
    suspected_failure_modes: List[str]
    recommended_action: str
    status: ApprovalStatus
    created_at: str
    operator_comment: Optional[str]


class MaintenanceAgentState(TypedDict, total=False):
    """État complet transmis entre les nœuds du graphe LangGraph."""

    # Entrées initiales
    machine_id: str
    sensor_readings: Dict[str, Any]

    # Résultats calculés par les modèles ML (Nœud 1)
    ml_prediction: MLPredictionResult

    # Diagnostic physique et niveau d'alerte (Nœud 2)
    suspected_modes: List[str]
    diagnostic_findings: List[str]
    severity: SeverityLevel
    requires_work_order: bool

    # Interprétation et recommandations générées par le LLM ou fallback (Nœud 3)
    interpretation_source: str
    diagnosis_summary: str
    recommendations: List[str]

    # Gestion de l'ordre de travail et validation humaine (Nœuds 4 et 5)
    work_order: Optional[WorkOrder]
    approval_status: ApprovalStatus
    operator_decision: Optional[str]
    operator_comment: Optional[str]
