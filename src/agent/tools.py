"""Outils métier et connecteurs aux modèles ML pour l'agent de maintenance."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple
import uuid

import joblib
import numpy as np
import pandas as pd
from langchain_core.tools import tool

from src.ml.anomaly_detection import predict_anomalies
from src.ml.preprocessing import get_feature_names
from src.ml.train import predict_failure_risk

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

OSF_THRESHOLDS_BY_TYPE: Dict[str, float] = {
    "L": 11000.0,
    "M": 12000.0,
    "H": 13000.0,
}


@lru_cache(maxsize=1)
def load_ml_artifacts(models_dir: Path = MODELS_DIR) -> Tuple[Any, Any, Any]:
    """Charge et met en cache le préprocesseur, l'Isolation Forest et le classifieur."""
    preprocessor_path = models_dir / "preprocessor.joblib"
    anomaly_path = models_dir / "anomaly_detector.joblib"
    classifier_path = models_dir / "classifier.joblib"

    missing = [
        str(p) for p in (preprocessor_path, anomaly_path, classifier_path) if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Artefacts ML manquants : "
            + ", ".join(missing)
            + ". Exécutez d'abord les scripts des Phases 3 et 4."
        )

    preprocessor = joblib.load(preprocessor_path)
    anomaly_detector = joblib.load(anomaly_path)
    classifier = joblib.load(classifier_path)
    return preprocessor, anomaly_detector, classifier


def evaluate_machine_ml(
    machine_type: str,
    air_temperature: float,
    process_temperature: float,
    rotational_speed: int,
    torque: float,
    tool_wear: int,
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Exécute la chaîne complète : Prétraitement -> Isolation Forest -> Random Forest."""
    preprocessor, anomaly_detector, classifier = load_ml_artifacts(models_dir)

    raw_df = pd.DataFrame(
        [
            {
                "Type": machine_type,
                "Air temperature": float(air_temperature),
                "Process temperature": float(process_temperature),
                "Rotational speed": int(rotational_speed),
                "Torque": float(torque),
                "Tool wear": int(tool_wear),
            }
        ]
    )

    feature_names = get_feature_names(preprocessor)
    X_trans = pd.DataFrame(preprocessor.transform(raw_df), columns=feature_names)

    is_anomaly_arr, anomaly_score_arr = predict_anomalies(anomaly_detector, X_trans)
    is_failure_arr, failure_prob_arr = predict_failure_risk(classifier, X_trans)

    temp_diff_k = float(process_temperature - air_temperature)
    power_w = float(torque * (rotational_speed * 2.0 * np.pi / 60.0))
    wear_torque_min_nm = float(tool_wear * torque)

    return {
        "is_failure_predicted": bool(is_failure_arr[0] == 1),
        "failure_probability": round(float(failure_prob_arr[0]), 4),
        "is_anomaly_detected": bool(is_anomaly_arr[0] == 1),
        "anomaly_score": round(float(anomaly_score_arr[0]), 4),
        "temp_diff_k": round(temp_diff_k, 2),
        "power_w": round(power_w, 2),
        "wear_torque_min_nm": round(wear_torque_min_nm, 2),
    }


def analyze_physical_risks(
    sensor_readings: Dict[str, Any],
    ml_prediction: Dict[str, Any],
) -> Dict[str, Any]:
    """Croise les prédictions ML avec les lois physiques AI4I 2020 et évalue la sévérité."""
    machine_type = str(sensor_readings.get("Type", "L")).upper()
    rotational_speed = int(sensor_readings["rotational_speed"])
    tool_wear = int(sensor_readings["tool_wear"])

    temp_diff = float(ml_prediction["temp_diff_k"])
    power_w = float(ml_prediction["power_w"])
    wear_torque = float(ml_prediction["wear_torque_min_nm"])
    failure_prob = float(ml_prediction["failure_probability"])
    is_anomaly = bool(ml_prediction["is_anomaly_detected"])
    anomaly_score = float(ml_prediction["anomaly_score"])

    suspected_modes: List[str] = []
    findings: List[str] = []

    # 1. Règle thermique HDF (Heat Dissipation Failure)
    if temp_diff < 8.6 and rotational_speed < 1380:
        suspected_modes.append("HDF")
        findings.append(
            f"Risque thermique (HDF) : écart de température faible ({temp_diff:.2f} K < 8.6 K) "
            f"combiné à une vitesse réduite ({rotational_speed} rpm < 1380 rpm)."
        )

    # 2. Règle de puissance PWF (Power Failure)
    if power_w < 3500.0 or power_w > 9000.0:
        suspected_modes.append("PWF")
        findings.append(
            f"Défaut de puissance (PWF) : puissance mécanique de {power_w:.1f} W "
            "hors de la plage nominale [3500 W, 9000 W]."
        )

    # 3. Règle de surcharge OSF (Overstrain Failure)
    osf_limit = OSF_THRESHOLDS_BY_TYPE.get(machine_type, 11000.0)
    if wear_torque > osf_limit:
        suspected_modes.append("OSF")
        findings.append(
            f"Surcharge mécanique (OSF) : produit usure × couple = {wear_torque:.0f} min·Nm "
            f"> seuil critique de {osf_limit:.0f} min·Nm pour le type {machine_type}."
        )

    # 4. Règle métier d'usure outil TWF (compense la limite de rappel du Random Forest sur TWF)
    if tool_wear >= 200:
        suspected_modes.append("TWF")
        findings.append(
            f"Usure critique de l'outil (TWF) : {tool_wear} min accumulées (>= 200 min)."
        )
    elif tool_wear >= 170:
        findings.append(
            f"Usure avancée de l'outil : {tool_wear} min (approche du seuil préventif de 200 min)."
        )

    if is_anomaly and not findings:
        findings.append(
            f"Comportement statistique atypique détecté par Isolation Forest (score = {anomaly_score:.2%})."
        )

    # Détermination du niveau de sévérité global
    if failure_prob >= 0.50 or len(suspected_modes) >= 1 and (failure_prob >= 0.35 or tool_wear >= 210):
        severity = "CRITIQUE"
    elif (
        failure_prob >= 0.25
        or is_anomaly
        or len(suspected_modes) >= 1
        or tool_wear >= 170
    ):
        severity = "SURVEILLANCE"
    else:
        severity = "NORMAL"

    if not findings:
        findings.append(
            "Tous les paramètres capteurs et grandeurs physiques sont dans les plages nominales."
        )

    requires_work_order = severity in ("SURVEILLANCE", "CRITIQUE")
    return {
        "suspected_modes": suspected_modes,
        "diagnostic_findings": findings,
        "severity": severity,
        "requires_work_order": requires_work_order,
    }


def create_work_order_draft(
    machine_id: str,
    severity: str,
    suspected_modes: List[str],
    recommended_action: str,
) -> Dict[str, Any]:
    """Construit un brouillon structuré d'ordre de travail en attente de validation humaine."""
    priority = "URGENTE (P1)" if severity == "CRITIQUE" else "PRÉVENTIVE (P2)"
    short_id = uuid.uuid4().hex[:8].upper()
    return {
        "work_order_id": f"WO-{short_id}",
        "machine_id": machine_id,
        "priority": priority,
        "suspected_failure_modes": suspected_modes or ["ANOMALIE_GENERALE"],
        "recommended_action": recommended_action,
        "status": "PENDING_APPROVAL",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "operator_comment": None,
    }


@tool
def predict_machine_health_tool(
    machine_type: str,
    air_temperature: float,
    process_temperature: float,
    rotational_speed: int,
    torque: float,
    tool_wear: int,
) -> Dict[str, Any]:
    """Évalue la santé d'une machine via les modèles ML (Isolation Forest + Random Forest) et les règles physiques."""
    ml_res = evaluate_machine_ml(
        machine_type=machine_type,
        air_temperature=air_temperature,
        process_temperature=process_temperature,
        rotational_speed=rotational_speed,
        torque=torque,
        tool_wear=tool_wear,
    )
    readings = {
        "Type": machine_type,
        "air_temperature": air_temperature,
        "process_temperature": process_temperature,
        "rotational_speed": rotational_speed,
        "torque": torque,
        "tool_wear": tool_wear,
    }
    risk_res = analyze_physical_risks(readings, ml_res)
    return {**ml_res, **risk_res}


@tool
def draft_maintenance_work_order_tool(
    machine_id: str,
    severity: str,
    suspected_modes: List[str],
    recommended_action: str,
) -> Dict[str, Any]:
    """Crée un ordre de travail simulé en statut PENDING_APPROVAL."""
    return create_work_order_draft(
        machine_id=machine_id,
        severity=severity,
        suspected_modes=suspected_modes,
        recommended_action=recommended_action,
    )
