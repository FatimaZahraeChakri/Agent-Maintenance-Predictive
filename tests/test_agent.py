"""Tests unitaires et d'intégration pour l'agent intelligent LangGraph."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.agent import llm as llm_module
from src.agent.graph import (
    build_maintenance_graph,
    resume_work_order_approval,
    run_diagnosis,
)

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def _require_ml_models() -> None:
    required = [
        MODELS_DIR / "preprocessor.joblib",
        MODELS_DIR / "anomaly_detector.joblib",
        MODELS_DIR / "classifier.joblib",
    ]
    if not all(p.exists() for p in required):
        pytest.skip("Les modèles ML des phases 3 et 4 doivent être générés.")


def test_agent_normal_machine_completes_without_work_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Une machine saine ne génère pas d'ordre de travail et ne bloque pas sur validation."""
    _require_ml_models()
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    graph = build_maintenance_graph()
    res = run_diagnosis(
        machine_id="M-TEST-OK",
        sensor_readings={
            "Type": "M",
            "air_temperature": 298.5,
            "process_temperature": 309.0,
            "rotational_speed": 1520,
            "torque": 40.0,
            "tool_wear": 40,
        },
        graph=graph,
    )
    state = res["state"]

    assert "__interrupt__" not in state
    assert state["severity"] == "NORMAL"
    assert state["requires_work_order"] is False
    assert state["work_order"] is None
    assert state["approval_status"] == "NOT_REQUIRED"
    assert state["interpretation_source"] == "deterministic_fallback"
    assert len(state["recommendations"]) >= 1


def test_agent_critical_machine_interrupt_and_approve(monkeypatch: pytest.MonkeyPatch) -> None:
    """Une machine critique crée un ordre, met le graphe en pause, puis valide après approbation."""
    _require_ml_models()
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    graph = build_maintenance_graph()
    res = run_diagnosis(
        machine_id="M-TEST-CRIT",
        sensor_readings={
            "Type": "L",
            "air_temperature": 303.0,
            "process_temperature": 311.0,
            "rotational_speed": 1300,
            "torque": 62.0,
            "tool_wear": 195,
        },
        graph=graph,
    )
    state = res["state"]

    assert "__interrupt__" in state
    assert state["severity"] == "CRITIQUE"
    assert "HDF" in state["suspected_modes"]
    assert "OSF" in state["suspected_modes"]
    assert state["work_order"]["status"] == "PENDING_APPROVAL"

    resumed = resume_work_order_approval(
        graph=graph,
        thread_id=res["thread_id"],
        decision="approved",
        comment="Technicien assigné.",
    )
    final_state = resumed["state"]
    assert final_state["approval_status"] == "APPROVED"
    assert final_state["work_order"]["status"] == "APPROVED"
    assert final_state["work_order"]["operator_comment"] == "Technicien assigné."


def test_agent_tool_wear_rule_and_human_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que la règle TWF (>= 200 min) déclenche une alerte et gère le rejet humain."""
    _require_ml_models()
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    graph = build_maintenance_graph()
    res = run_diagnosis(
        machine_id="M-TEST-TWF",
        sensor_readings={
            "Type": "H",
            "air_temperature": 299.0,
            "process_temperature": 309.5,
            "rotational_speed": 1500,
            "torque": 38.0,
            "tool_wear": 225,
        },
        graph=graph,
    )
    state = res["state"]

    assert "__interrupt__" in state
    assert "TWF" in state["suspected_modes"]
    assert state["severity"] in ("SURVEILLANCE", "CRITIQUE")

    resumed = resume_work_order_approval(
        graph=graph,
        thread_id=res["thread_id"],
        decision="rejected",
        comment="Changement différé en fin de lot.",
    )
    assert resumed["state"]["approval_status"] == "REJECTED"
    assert resumed["state"]["work_order"]["status"] == "REJECTED"


def test_agent_uses_gemini_when_api_key_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie le chemin d'appel Gemini via un mock propre (sans appel réseau réel)."""
    _require_ml_models()
    monkeypatch.setenv("LLM_API_KEY", "fake-test-key-123")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")

    class FakeStructuredLLM:
        def invoke(self, prompt: str) -> llm_module.MaintenanceInterpretation:
            assert "M-TEST-LLM" in prompt
            return llm_module.MaintenanceInterpretation(
                diagnosis_summary="Synthèse Gemini mockée : paramètres nominaux.",
                recommendations=["Action mockée 1", "Action mockée 2"],
            )

    class FakeChatGoogleGenerativeAI:
        def __init__(self, model: str, google_api_key: str, temperature: float) -> None:
            assert model == "gemini-2.5-flash"
            assert google_api_key == "fake-test-key-123"

        def with_structured_output(self, schema: object) -> FakeStructuredLLM:
            return FakeStructuredLLM()

    import langchain_google_genai

    monkeypatch.setattr(
        langchain_google_genai,
        "ChatGoogleGenerativeAI",
        FakeChatGoogleGenerativeAI,
    )

    graph = build_maintenance_graph()
    res = run_diagnosis(
        machine_id="M-TEST-LLM",
        sensor_readings={
            "Type": "M",
            "air_temperature": 298.5,
            "process_temperature": 309.0,
            "rotational_speed": 1520,
            "torque": 40.0,
            "tool_wear": 45,
        },
        graph=graph,
    )
    state = res["state"]
    assert state["interpretation_source"] == "gemini:gemini-2.5-flash"
    assert state["diagnosis_summary"] == "Synthèse Gemini mockée : paramètres nominaux."
    assert state["recommendations"] == ["Action mockée 1", "Action mockée 2"]
