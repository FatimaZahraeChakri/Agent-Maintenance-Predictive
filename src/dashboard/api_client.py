"""Client HTTP modulaire permettant au dashboard Streamlit de dialoguer avec FastAPI."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import requests


class MaintenanceAPIClient:
    """Client léger encapsulant les appels REST vers le backend FastAPI."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: int = 15) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def get_health(self) -> Dict[str, Any]:
        """Vérifie la disponibilité de l'API, de la base de données et des modèles ML."""
        resp = requests.get(f"{self.base_url}/health", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def list_machines(self) -> List[Dict[str, Any]]:
        """Récupère la liste des machines enregistrées."""
        resp = requests.get(f"{self.base_url}/machines", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def list_predictions(
        self,
        machine_id: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        """Récupère l'historique des prédictions avec filtres optionnels."""
        params: Dict[str, Any] = {"limit": limit}
        if machine_id:
            params["machine_id"] = machine_id
        if severity:
            params["severity"] = severity
        resp = requests.get(f"{self.base_url}/predictions", params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def predict_and_diagnose(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Envoie des mesures capteurs et récupère le diagnostic ML + Agent LangGraph."""
        resp = requests.post(
            f"{self.base_url}/predict-and-diagnose",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def list_work_orders(
        self,
        status: Optional[str] = None,
        machine_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Récupère les ordres de travail générés."""
        params: Dict[str, Any] = {}
        if status:
            params["status"] = status
        if machine_id:
            params["machine_id"] = machine_id
        resp = requests.get(f"{self.base_url}/work-orders", params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def submit_work_order_decision(
        self,
        work_order_id: str,
        decision: str,
        comment: str = "",
    ) -> Dict[str, Any]:
        """Soumet une validation ou un rejet humain pour un ordre en attente."""
        resp = requests.post(
            f"{self.base_url}/work-orders/{work_order_id}/decision",
            json={"decision": decision, "comment": comment},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def export_predictions_csv(self) -> str:
        """Télécharge l'export CSV complet des prédictions (format prêt pour Power BI)."""
        resp = requests.get(f"{self.base_url}/export/predictions.csv", timeout=self.timeout)
        resp.raise_for_status()
        return resp.text

    def export_work_orders_csv(self) -> str:
        """Télécharge l'export CSV complet des ordres de travail (format prêt pour Power BI)."""
        resp = requests.get(f"{self.base_url}/export/work-orders.csv", timeout=self.timeout)
        resp.raise_for_status()
        return resp.text

