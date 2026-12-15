"""Tests pour les exports CSV Power BI et le client HTTP du dashboard."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from src.api.main import app
from src.dashboard.api_client import MaintenanceAPIClient
from src.db.database import create_db_engine, get_db, init_db

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
APP_PATH = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient, None, None]:
    """TestClient isolé avec base SQLite temporaire."""
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    db_path = tmp_path / "test_export.db"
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


def test_powerbi_csv_exports_return_valid_csv(client: TestClient) -> None:
    """Vérifie que les routes /export/*.csv renvoient un CSV exploitable par Power BI."""
    required = [
        MODELS_DIR / "preprocessor.joblib",
        MODELS_DIR / "anomaly_detector.joblib",
        MODELS_DIR / "classifier.joblib",
    ]
    if not all(p.exists() for p in required):
        pytest.skip("Les modèles ML doivent être générés.")

    # Génère un diagnostic critique + ordre de travail
    diag = client.post(
        "/predict-and-diagnose",
        json={
            "machine_id": "M-PBI-01",
            "machine_type": "L",
            "air_temperature": 303.0,
            "process_temperature": 311.0,
            "rotational_speed": 1300,
            "torque": 62.0,
            "tool_wear": 195,
        },
    )
    assert diag.status_code == 200

    res_pred = client.get("/export/predictions.csv")
    assert res_pred.status_code == 200
    assert "text/csv" in res_pred.headers["content-type"]
    rows_pred = list(csv.DictReader(io.StringIO(res_pred.text)))
    assert len(rows_pred) == 1
    assert rows_pred[0]["machine_id"] == "M-PBI-01"
    assert rows_pred[0]["severity"] == "CRITIQUE"

    res_wo = client.get("/export/work-orders.csv")
    assert res_wo.status_code == 200
    rows_wo = list(csv.DictReader(io.StringIO(res_wo.text)))
    assert len(rows_wo) == 1
    assert rows_wo[0]["machine_id"] == "M-PBI-01"
    assert rows_wo[0]["status"] == "PENDING_APPROVAL"


def test_dashboard_api_client_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que MaintenanceAPIClient construit correctement ses appels REST."""
    captured: list[tuple[str, str]] = []

    class FakeResponse:
        def __init__(self, json_data=None, text_data: str = "") -> None:
            self._json = json_data
            self.text = text_data

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return self._json

    def fake_get(url: str, **kwargs) -> FakeResponse:
        captured.append(("GET", url))
        if url.endswith("/health"):
            return FakeResponse({"status": "ok", "database_dialect": "sqlite", "ml_models_loaded": True})
        if url.endswith(".csv"):
            return FakeResponse(text_data="col1,col2\n1,2\n")
        return FakeResponse([])

    def fake_post(url: str, **kwargs) -> FakeResponse:
        captured.append(("POST", url))
        return FakeResponse({"status": "APPROVED"})

    import src.dashboard.api_client as client_mod

    monkeypatch.setattr(client_mod.requests, "get", fake_get)
    monkeypatch.setattr(client_mod.requests, "post", fake_post)

    api = MaintenanceAPIClient(base_url="http://127.0.0.1:8000/")
    assert api.get_health()["status"] == "ok"
    assert api.export_predictions_csv().startswith("col1,col2")
    assert api.submit_work_order_decision("WO-123", "approved", "OK")["status"] == "APPROVED"

    assert ("GET", "http://127.0.0.1:8000/health") in captured
    assert ("GET", "http://127.0.0.1:8000/export/predictions.csv") in captured
    assert ("POST", "http://127.0.0.1:8000/work-orders/WO-123/decision") in captured


def test_streamlit_app_renders_cleanly_when_api_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que le dashboard affiche un message propre sans exception si l'API est hors ligne."""
    import requests
    from streamlit.testing.v1 import AppTest

    def fail_health(self):
        raise requests.ConnectionError("Backend hors ligne")

    monkeypatch.setattr(MaintenanceAPIClient, "get_health", fail_health)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    assert len(at.exception) == 0
    assert len(at.sidebar) == 0
    assert len(at.error) == 1
    assert "Impossible de joindre le backend FastAPI" in at.error[0].value


def test_streamlit_app_uses_sidebar_navigation_when_api_online(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie le rendu AppTest avec une navigation latérale sans onglets horizontaux."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(
        MaintenanceAPIClient,
        "get_health",
        lambda self: {"status": "ok", "database_dialect": "postgresql", "ml_models_loaded": True},
    )
    monkeypatch.setattr(
        MaintenanceAPIClient,
        "list_machines",
        lambda self: [{"id": 1, "machine_id": "M-204", "machine_type": "L", "location": "Atelier"}],
    )
    monkeypatch.setattr(
        MaintenanceAPIClient,
        "list_predictions",
        lambda self, **kwargs: [
            {
                "id": 1,
                "machine_id": "M-204",
                "machine_type": "L",
                "air_temperature": 303.0,
                "process_temperature": 311.0,
                "rotational_speed": 1300,
                "torque": 62.0,
                "tool_wear": 195,
                "temp_diff_k": 8.0,
                "power_w": 8440.41,
                "wear_torque_min_nm": 12090.0,
                "is_failure_predicted": True,
                "failure_probability": 0.9669,
                "is_anomaly_detected": True,
                "anomaly_score": 0.5025,
                "severity": "CRITIQUE",
                "suspected_modes": ["HDF", "OSF"],
                "diagnostic_findings": ["Surchauffe et surcharge"],
                "interpretation_source": "deterministic_fallback",
                "diagnosis_summary": "Alerte critique sur M-204.",
                "recommendations": ["Vérifier le refroidissement."],
                "thread_id": "thread-1",
                "created_at": "2026-12-09T07:00:00Z",
            }
        ],
    )
    monkeypatch.setattr(
        MaintenanceAPIClient,
        "list_work_orders",
        lambda self, **kwargs: [
            {
                "work_order_id": "WO-1234ABCD",
                "machine_id": "M-204",
                "prediction_id": 1,
                "thread_id": "thread-1",
                "priority": "URGENTE (P1)",
                "suspected_failure_modes": ["HDF", "OSF"],
                "recommended_action": "Vérifier le refroidissement.",
                "status": "PENDING_APPROVAL",
                "operator_comment": None,
                "created_at": "2026-12-09T07:00:00Z",
                "updated_at": "2026-12-09T07:00:00Z",
            }
        ],
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    assert len(at.exception) == 0
    assert len(at.sidebar) == 0
    assert len(at.tabs) == 0
    assert [m.value for m in at.metric] == ["1", "1", "1", "1"]

