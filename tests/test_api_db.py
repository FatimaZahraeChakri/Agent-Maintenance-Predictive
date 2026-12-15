"""Tests d'intégration pour l'API FastAPI et la persistance SQLAlchemy."""

from __future__ import annotations

from pathlib import Path
from typing import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from src.api.main import app
from src.db.database import create_db_engine, get_db, init_db

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def _require_ml_models() -> None:
    required = [
        MODELS_DIR / "preprocessor.joblib",
        MODELS_DIR / "anomaly_detector.joblib",
        MODELS_DIR / "classifier.joblib",
    ]
    if not all(p.exists() for p in required):
        pytest.skip("Les modèles ML des phases 3 et 4 doivent être générés.")


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient, None, None]:
    """Fournit un TestClient FastAPI isolé utilisant une base SQLite temporaire."""
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    db_path = tmp_path / "test_maintenance.db"
    test_engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(target_engine=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_endpoint(client: TestClient) -> None:
    """Vérifie que /health répond OK avec le dialecte DB et l'état des modèles."""
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database_dialect"] == "sqlite"


def test_register_and_list_machines(client: TestClient) -> None:
    """Vérifie l'enregistrement d'une machine et le rejet des doublons (409)."""
    payload = {"machine_id": "M-500", "machine_type": "M", "location": "Ligne B"}
    res_create = client.post("/machines", json=payload)
    assert res_create.status_code == 201
    assert res_create.json()["machine_id"] == "M-500"

    res_dup = client.post("/machines", json=payload)
    assert res_dup.status_code == 409

    res_list = client.get("/machines")
    assert res_list.status_code == 200
    ids = [m["machine_id"] for m in res_list.json()]
    assert "M-500" in ids


def test_predict_validation_rejects_invalid_payload(client: TestClient) -> None:
    """Vérifie la validation Pydantic (erreur 422 si type inconnu ou vitesse négative)."""
    bad_payload = {
        "machine_id": "M-ERR",
        "machine_type": "X",
        "air_temperature": 300.0,
        "process_temperature": 310.0,
        "rotational_speed": -100,
        "torque": 40.0,
        "tool_wear": 50,
    }
    res = client.post("/predict-and-diagnose", json=bad_payload)
    assert res.status_code == 422


def test_predict_normal_machine_persists_without_work_order(client: TestClient) -> None:
    """Une machine saine est enregistrée dans predictions sans créer d'ordre de travail."""
    _require_ml_models()

    res = client.post(
        "/predict-and-diagnose",
        json={
            "machine_id": "M-101",
            "machine_type": "M",
            "air_temperature": 298.5,
            "process_temperature": 309.0,
            "rotational_speed": 1520,
            "torque": 40.0,
            "tool_wear": 45,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["severity"] == "NORMAL"
    assert data["awaiting_human_approval"] is False
    assert data["work_order"] is None

    history = client.get("/predictions", params={"machine_id": "M-101"})
    assert history.status_code == 200
    assert len(history.json()) == 1


def test_critical_diagnosis_work_order_and_human_decision_flow(client: TestClient) -> None:
    """Test complet : Diagnostic critique -> Ordre PENDING_APPROVAL -> Décision humaine APPROVED."""
    _require_ml_models()

    diag_res = client.post(
        "/predict-and-diagnose",
        json={
            "machine_id": "M-204",
            "machine_type": "L",
            "air_temperature": 303.0,
            "process_temperature": 311.0,
            "rotational_speed": 1300,
            "torque": 62.0,
            "tool_wear": 195,
        },
    )
    assert diag_res.status_code == 200
    diag = diag_res.json()
    assert diag["severity"] == "CRITIQUE"
    assert diag["awaiting_human_approval"] is True
    assert diag["work_order"] is not None
    wo_id = diag["work_order"]["work_order_id"]
    assert diag["work_order"]["status"] == "PENDING_APPROVAL"

    # Vérifie que l'ordre apparaît dans la liste PENDING_APPROVAL
    pending = client.get("/work-orders", params={"status": "PENDING_APPROVAL"})
    assert pending.status_code == 200
    assert any(w["work_order_id"] == wo_id for w in pending.json())

    # Validation humaine
    decision_res = client.post(
        f"/work-orders/{wo_id}/decision",
        json={"decision": "approved", "comment": "Intervention validée par le responsable."},
    )
    assert decision_res.status_code == 200
    updated_wo = decision_res.json()
    assert updated_wo["status"] == "APPROVED"
    assert updated_wo["operator_comment"] == "Intervention validée par le responsable."

    # Une seconde décision sur le même ordre déjà traité doit renvoyer 409
    second_res = client.post(
        f"/work-orders/{wo_id}/decision",
        json={"decision": "rejected", "comment": "Tentative doublon."},
    )
    assert second_res.status_code == 409
