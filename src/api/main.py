"""API backend FastAPI connectant PostgreSQL/SQLAlchemy, les modèles ML et l'agent LangGraph."""

from __future__ import annotations

from contextlib import asynccontextmanager
import csv
import io
from pathlib import Path
import sys
from typing import List, Optional

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fastapi import Depends, FastAPI, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from src.agent.graph import (
    build_maintenance_graph,
    resume_work_order_approval,
    run_diagnosis,
)
from src.agent.tools import load_ml_artifacts
from src.api.schemas import (
    DiagnosisResponse,
    HealthResponse,
    MachineCreate,
    MachineResponse,
    PredictionRecordResponse,
    SensorInput,
    WorkOrderDecisionRequest,
    WorkOrderResponse,
)
from src.db.database import get_db, init_db
from src.db.models import Machine, SensorPrediction, WorkOrder


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise les tables de base de données et prépare le graphe LangGraph au démarrage."""
    init_db()
    app.state.maintenance_graph = build_maintenance_graph()
    yield


app = FastAPI(
    title="API Agent de Maintenance Prédictive",
    description=(
        "Backend REST exposant la surveillance machine, la détection d'anomalies (Isolation Forest), "
        "la prédiction de panne (Random Forest), l'orchestration LangGraph et la gestion des ordres de travail."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _get_graph(app_instance: FastAPI) -> object:
    """Retourne le graphe LangGraph stocké sur l'application (ou l'initialise au besoin)."""
    if not hasattr(app_instance.state, "maintenance_graph"):
        app_instance.state.maintenance_graph = build_maintenance_graph()
    return app_instance.state.maintenance_graph


@app.get("/health", response_model=HealthResponse, tags=["Système"])
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Vérifie l'état du serveur API, de la base de données et des modèles ML."""
    dialect = db.bind.dialect.name if db.bind is not None else "unknown"
    models_ok = True
    try:
        load_ml_artifacts()
    except FileNotFoundError:
        models_ok = False

    return HealthResponse(
        status="ok",
        database_dialect=dialect,
        ml_models_loaded=models_ok,
    )


@app.post(
    "/machines",
    response_model=MachineResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Machines"],
)
def register_machine(payload: MachineCreate, db: Session = Depends(get_db)) -> Machine:
    """Enregistre une nouvelle machine industrielle dans la base de données."""
    existing = db.query(Machine).filter(Machine.machine_id == payload.machine_id).first()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"La machine '{payload.machine_id}' existe déjà.",
        )

    machine = Machine(
        machine_id=payload.machine_id,
        machine_type=payload.machine_type,
        location=payload.location,
    )
    db.add(machine)
    db.commit()
    db.refresh(machine)
    return machine


@app.get("/machines", response_model=List[MachineResponse], tags=["Machines"])
def list_machines(db: Session = Depends(get_db)) -> List[Machine]:
    """Retourne la liste des machines enregistrées."""
    return db.query(Machine).order_by(Machine.machine_id.asc()).all()


@app.post("/predict-and-diagnose", response_model=DiagnosisResponse, tags=["Diagnostic IA"])
def predict_and_diagnose(
    payload: SensorInput,
    db: Session = Depends(get_db),
) -> DiagnosisResponse:
    """Exécute le diagnostic complet (ML + LangGraph), persiste en base et crée un ordre si nécessaire."""
    machine = db.query(Machine).filter(Machine.machine_id == payload.machine_id).first()
    if machine is None:
        machine = Machine(
            machine_id=payload.machine_id,
            machine_type=payload.machine_type,
            location=payload.location or "Atelier Principal",
        )
        db.add(machine)
        db.flush()

    sensor_readings = {
        "Type": payload.machine_type,
        "air_temperature": payload.air_temperature,
        "process_temperature": payload.process_temperature,
        "rotational_speed": payload.rotational_speed,
        "torque": payload.torque,
        "tool_wear": payload.tool_wear,
    }

    graph = _get_graph(app)
    agent_output = run_diagnosis(
        machine_id=payload.machine_id,
        sensor_readings=sensor_readings,
        graph=graph,
    )
    thread_id = agent_output["thread_id"]
    state = agent_output["state"]
    ml = state["ml_prediction"]

    prediction_row = SensorPrediction(
        machine_id=payload.machine_id,
        machine_type=payload.machine_type,
        air_temperature=payload.air_temperature,
        process_temperature=payload.process_temperature,
        rotational_speed=payload.rotational_speed,
        torque=payload.torque,
        tool_wear=payload.tool_wear,
        temp_diff_k=ml["temp_diff_k"],
        power_w=ml["power_w"],
        wear_torque_min_nm=ml["wear_torque_min_nm"],
        is_failure_predicted=ml["is_failure_predicted"],
        failure_probability=ml["failure_probability"],
        is_anomaly_detected=ml["is_anomaly_detected"],
        anomaly_score=ml["anomaly_score"],
        severity=state["severity"],
        suspected_modes=state["suspected_modes"],
        diagnostic_findings=state["diagnostic_findings"],
        interpretation_source=state["interpretation_source"],
        diagnosis_summary=state["diagnosis_summary"],
        recommendations=state["recommendations"],
        thread_id=thread_id,
    )
    db.add(prediction_row)
    db.flush()

    work_order_row: Optional[WorkOrder] = None
    draft_wo = state.get("work_order")
    if draft_wo is not None:
        work_order_row = WorkOrder(
            work_order_id=draft_wo["work_order_id"],
            machine_id=payload.machine_id,
            prediction_id=prediction_row.id,
            thread_id=thread_id,
            priority=draft_wo["priority"],
            suspected_failure_modes=draft_wo["suspected_failure_modes"],
            recommended_action=draft_wo["recommended_action"],
            status=draft_wo["status"],
            operator_comment=draft_wo.get("operator_comment"),
        )
        db.add(work_order_row)

    db.commit()
    db.refresh(prediction_row)
    if work_order_row is not None:
        db.refresh(work_order_row)

    return DiagnosisResponse(
        machine_id=payload.machine_id,
        prediction_id=prediction_row.id,
        thread_id=thread_id,
        ml_prediction=ml,
        severity=state["severity"],
        suspected_modes=state["suspected_modes"],
        diagnostic_findings=state["diagnostic_findings"],
        interpretation_source=state["interpretation_source"],
        diagnosis_summary=state["diagnosis_summary"],
        recommendations=state["recommendations"],
        awaiting_human_approval="__interrupt__" in state,
        work_order=(
            WorkOrderResponse.model_validate(work_order_row)
            if work_order_row is not None
            else None
        ),
    )


@app.get("/predictions", response_model=List[PredictionRecordResponse], tags=["Historique"])
def list_predictions(
    machine_id: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> List[SensorPrediction]:
    """Consulte l'historique des prédictions et diagnostics, avec filtres optionnels."""
    query = db.query(SensorPrediction)
    if machine_id:
        query = query.filter(SensorPrediction.machine_id == machine_id)
    if severity:
        query = query.filter(SensorPrediction.severity == severity.upper())
    return query.order_by(SensorPrediction.created_at.desc(), SensorPrediction.id.desc()).limit(limit).all()


@app.get("/work-orders", response_model=List[WorkOrderResponse], tags=["Ordres de travail"])
def list_work_orders(
    status_filter: Optional[str] = Query(default=None, alias="status"),
    machine_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> List[WorkOrder]:
    """Liste les ordres de travail générés par l'agent."""
    query = db.query(WorkOrder)
    if status_filter:
        query = query.filter(WorkOrder.status == status_filter.upper())
    if machine_id:
        query = query.filter(WorkOrder.machine_id == machine_id)
    return query.order_by(WorkOrder.created_at.desc(), WorkOrder.id.desc()).all()


@app.post(
    "/work-orders/{work_order_id}/decision",
    response_model=WorkOrderResponse,
    tags=["Ordres de travail"],
)
def submit_work_order_decision(
    work_order_id: str,
    payload: WorkOrderDecisionRequest,
    db: Session = Depends(get_db),
) -> WorkOrder:
    """Applique la décision humaine (approbation ou rejet) sur un ordre en attente."""
    work_order = (
        db.query(WorkOrder)
        .filter(WorkOrder.work_order_id == work_order_id)
        .first()
    )
    if work_order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ordre de travail '{work_order_id}' introuvable.",
        )

    if work_order.status != "PENDING_APPROVAL":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"L'ordre '{work_order_id}' a déjà été traité (statut : {work_order.status}).",
        )

    final_status = "APPROVED" if payload.decision == "approved" else "REJECTED"

    # Reprend le thread LangGraph s'il est encore actif en mémoire pour garder l'état synchronisé
    if work_order.thread_id:
        graph = _get_graph(app)
        try:
            resumed = resume_work_order_approval(
                graph=graph,
                thread_id=work_order.thread_id,
                decision=payload.decision,
                comment=payload.comment,
            )
            final_status = resumed["state"]["work_order"]["status"]
        except Exception:
            pass

    work_order.status = final_status
    work_order.operator_comment = payload.comment.strip() or None
    db.commit()
    db.refresh(work_order)
    return work_order


@app.get("/export/predictions.csv", tags=["Export Power BI"])
def export_predictions_csv(db: Session = Depends(get_db)) -> Response:
    """Exporte l'historique des prédictions au format CSV (compatible Power BI Web)."""
    rows = (
        db.query(SensorPrediction)
        .order_by(SensorPrediction.created_at.desc(), SensorPrediction.id.desc())
        .all()
    )
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "prediction_id",
            "machine_id",
            "machine_type",
            "air_temperature",
            "process_temperature",
            "rotational_speed",
            "torque",
            "tool_wear",
            "temp_diff_k",
            "power_w",
            "wear_torque_min_nm",
            "is_failure_predicted",
            "failure_probability",
            "is_anomaly_detected",
            "anomaly_score",
            "severity",
            "suspected_modes",
            "interpretation_source",
            "thread_id",
            "created_at",
        ]
    )
    for row in rows:
        writer.writerow(
            [
                row.id,
                row.machine_id,
                row.machine_type,
                row.air_temperature,
                row.process_temperature,
                row.rotational_speed,
                row.torque,
                row.tool_wear,
                row.temp_diff_k,
                row.power_w,
                row.wear_torque_min_nm,
                row.is_failure_predicted,
                row.failure_probability,
                row.is_anomaly_detected,
                row.anomaly_score,
                row.severity,
                ";".join(row.suspected_modes or []),
                row.interpretation_source,
                row.thread_id,
                row.created_at.isoformat() if row.created_at else "",
            ]
        )

    return Response(
        content=buffer.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="predictions_powerbi.csv"'},
    )


@app.get("/export/work-orders.csv", tags=["Export Power BI"])
def export_work_orders_csv(db: Session = Depends(get_db)) -> Response:
    """Exporte les ordres de travail au format CSV (compatible Power BI Web)."""
    rows = (
        db.query(WorkOrder)
        .order_by(WorkOrder.created_at.desc(), WorkOrder.id.desc())
        .all()
    )
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "work_order_id",
            "machine_id",
            "prediction_id",
            "priority",
            "suspected_failure_modes",
            "recommended_action",
            "status",
            "operator_comment",
            "created_at",
            "updated_at",
        ]
    )
    for row in rows:
        writer.writerow(
            [
                row.work_order_id,
                row.machine_id,
                row.prediction_id,
                row.priority,
                ";".join(row.suspected_failure_modes or []),
                row.recommended_action,
                row.status,
                row.operator_comment or "",
                row.created_at.isoformat() if row.created_at else "",
                row.updated_at.isoformat() if row.updated_at else "",
            ]
        )

    return Response(
        content=buffer.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="work_orders_powerbi.csv"'},
    )
