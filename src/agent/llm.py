"""Interface LLM (Google Gemini) avec mécanisme de secours déterministe hors ligne."""

from __future__ import annotations

import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
PLACEHOLDER_KEYS = {"", "votre_cle_api_ici", "your_api_key_here"}


class MaintenanceInterpretation(BaseModel):
    """Format structuré attendu pour l'interprétation et les recommandations."""

    diagnosis_summary: str = Field(
        description="Résumé clair et concis (2-3 phrases) du diagnostic technique pour un opérateur."
    )
    recommendations: List[str] = Field(
        description="Liste de 2 à 4 actions de maintenance concrètes et ordonnées par priorité."
    )


def _get_configured_api_key() -> str | None:
    """Récupère la clé API configurée dans l'environnement (.env), en ignorant les valeurs factices."""
    raw_key = os.getenv("LLM_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    cleaned = raw_key.strip()
    if cleaned in PLACEHOLDER_KEYS:
        return None
    return cleaned


def generate_fallback_interpretation(
    machine_id: str,
    sensor_readings: Dict[str, Any],
    ml_prediction: Dict[str, Any],
    suspected_modes: List[str],
    diagnostic_findings: List[str],
    severity: str,
) -> Dict[str, Any]:
    """Génère une interprétation fiable basée sur les règles physiques sans appel réseau."""
    prob_pct = ml_prediction["failure_probability"] * 100.0
    anom_pct = ml_prediction["anomaly_score"] * 100.0
    tool_wear = int(sensor_readings["tool_wear"])

    if severity == "NORMAL":
        summary = (
            f"La machine {machine_id} fonctionne dans ses paramètres nominaux "
            f"(risque de panne estimé à {prob_pct:.1f} %, score d'anomalie à {anom_pct:.1f} %). "
            "Aucune dérive physique préoccupante n'est détectée."
        )
        recommendations = [
            "Poursuivre la surveillance automatique standard sans interrompre la production.",
            f"Planifier un contrôle visuel de routine lors du prochain palier d'usure (actuellement {tool_wear} min).",
        ]
    else:
        causes_txt = ", ".join(suspected_modes) if suspected_modes else "dérive multivariée"
        findings_txt = " ".join(diagnostic_findings)
        summary = (
            f"Alerte {severity} sur la machine {machine_id} (probabilité de panne : {prob_pct:.1f} %, "
            f"score d'anomalie : {anom_pct:.1f} %, modes suspectés : {causes_txt}). {findings_txt}"
        )

        recommendations = []
        if "HDF" in suspected_modes:
            recommendations.append(
                "Vérifier le circuit de refroidissement, les ventilateurs et la ventilation autour de la broche (risque HDF)."
            )
        if "PWF" in suspected_modes:
            recommendations.append(
                "Contrôler l'alimentation électrique, le variateur de vitesse et ajuster la consigne couple/régime (risque PWF)."
            )
        if "OSF" in suspected_modes:
            recommendations.append(
                "Réduire immédiatement l'effort de coupe (couple) et inspecter l'outillage soumis à une surcharge mécanique (risque OSF)."
            )
        if "TWF" in suspected_modes or tool_wear >= 170:
            recommendations.append(
                f"Programmer le remplacement préventif de l'outil coupant (usure actuelle : {tool_wear} min)."
            )
        if not recommendations:
            recommendations.append(
                "Effectuer une inspection physique complète des capteurs et du bloc moteur avant la prochaine série."
            )

    return {
        "interpretation_source": "deterministic_fallback",
        "diagnosis_summary": summary,
        "recommendations": recommendations,
    }


def build_prompt_text(
    machine_id: str,
    sensor_readings: Dict[str, Any],
    ml_prediction: Dict[str, Any],
    suspected_modes: List[str],
    diagnostic_findings: List[str],
    severity: str,
) -> str:
    """Construit un prompt technique structuré à partir des sorties ML vérifiées."""
    return (
        "Tu es un ingénieur expert en maintenance prédictive industrielle.\n"
        "Interprète les résultats suivants sans jamais inventer ni modifier les chiffres fournis.\n\n"
        f"Machine : {machine_id} (Type qualité : {sensor_readings.get('Type', 'N/A')})\n"
        f"Sévérité calculée : {severity}\n"
        f"Capteurs bruts : T_air={sensor_readings['air_temperature']} K, "
        f"T_process={sensor_readings['process_temperature']} K, "
        f"Vitesse={sensor_readings['rotational_speed']} rpm, "
        f"Couple={sensor_readings['torque']} Nm, "
        f"Usure outil={sensor_readings['tool_wear']} min\n"
        f"Grandeurs physiques : Delta_T={ml_prediction['temp_diff_k']} K, "
        f"Puissance={ml_prediction['power_w']} W, "
        f"Usure*Couple={ml_prediction['wear_torque_min_nm']} min.Nm\n"
        f"Modèles ML : Probabilité de panne (Random Forest)={ml_prediction['failure_probability']:.2%}, "
        f"Anomalie (Isolation Forest)={ml_prediction['is_anomaly_detected']} "
        f"(score={ml_prediction['anomaly_score']:.2%})\n"
        f"Modes suspectés : {suspected_modes or ['Aucun']}\n"
        f"Constats techniques : {' | '.join(diagnostic_findings)}\n\n"
        "Réponds en français de façon claire, actionnable et professionnelle."
    )


def generate_maintenance_interpretation(
    machine_id: str,
    sensor_readings: Dict[str, Any],
    ml_prediction: Dict[str, Any],
    suspected_modes: List[str],
    diagnostic_findings: List[str],
    severity: str,
) -> Dict[str, Any]:
    """Interroge Google Gemini si une clé API est configurée, sinon bascule sur le fallback."""
    api_key = _get_configured_api_key()
    model_name = os.getenv("LLM_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL

    if api_key is None:
        return generate_fallback_interpretation(
            machine_id=machine_id,
            sensor_readings=sensor_readings,
            ml_prediction=ml_prediction,
            suspected_modes=suspected_modes,
            diagnostic_findings=diagnostic_findings,
            severity=severity,
        )

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.2,
        )
        structured_llm = llm.with_structured_output(MaintenanceInterpretation)
        prompt = build_prompt_text(
            machine_id=machine_id,
            sensor_readings=sensor_readings,
            ml_prediction=ml_prediction,
            suspected_modes=suspected_modes,
            diagnostic_findings=diagnostic_findings,
            severity=severity,
        )
        result: MaintenanceInterpretation = structured_llm.invoke(prompt)
        return {
            "interpretation_source": f"gemini:{model_name}",
            "diagnosis_summary": result.diagnosis_summary,
            "recommendations": result.recommendations,
        }
    except Exception:
        return generate_fallback_interpretation(
            machine_id=machine_id,
            sensor_readings=sensor_readings,
            ml_prediction=ml_prediction,
            suspected_modes=suspected_modes,
            diagnostic_findings=diagnostic_findings,
            severity=severity,
        )
