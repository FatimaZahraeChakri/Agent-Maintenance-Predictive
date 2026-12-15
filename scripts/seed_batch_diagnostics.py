#!/usr/bin/env python3
"""Crée un lot de diagnostics de démonstration via l'API FastAPI locale."""

from __future__ import annotations

import argparse
from collections import Counter
import sys
from typing import Any

import requests


DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT = 15.0

SCENARIOS: list[dict[str, Any]] = [
    {
        "machine_id": "BATCH-L-01",
        "machine_type": "L",
        "air_temperature": 298.5,
        "process_temperature": 309.0,
        "rotational_speed": 1520,
        "torque": 40.0,
        "tool_wear": 35,
    },
    {
        "machine_id": "BATCH-M-01",
        "machine_type": "M",
        "air_temperature": 298.2,
        "process_temperature": 308.8,
        "rotational_speed": 1500,
        "torque": 42.0,
        "tool_wear": 65,
    },
    {
        "machine_id": "BATCH-H-01",
        "machine_type": "H",
        "air_temperature": 298.4,
        "process_temperature": 309.0,
        "rotational_speed": 1560,
        "torque": 37.0,
        "tool_wear": 50,
    },
    {
        "machine_id": "BATCH-L-02",
        "machine_type": "L",
        "air_temperature": 298.5,
        "process_temperature": 309.0,
        "rotational_speed": 1500,
        "torque": 40.0,
        "tool_wear": 180,
    },
    {
        "machine_id": "BATCH-M-02",
        "machine_type": "M",
        "air_temperature": 299.0,
        "process_temperature": 309.5,
        "rotational_speed": 1480,
        "torque": 45.0,
        "tool_wear": 175,
    },
    {
        "machine_id": "BATCH-L-03",
        "machine_type": "L",
        "air_temperature": 300.0,
        "process_temperature": 308.3,
        "rotational_speed": 1350,
        "torque": 45.0,
        "tool_wear": 95,
    },
    {
        "machine_id": "BATCH-L-04",
        "machine_type": "L",
        "air_temperature": 298.5,
        "process_temperature": 309.0,
        "rotational_speed": 1450,
        "torque": 62.0,
        "tool_wear": 185,
    },
    {
        "machine_id": "BATCH-M-03",
        "machine_type": "M",
        "air_temperature": 298.5,
        "process_temperature": 309.0,
        "rotational_speed": 1400,
        "torque": 65.0,
        "tool_wear": 190,
    },
    {
        "machine_id": "BATCH-L-05",
        "machine_type": "L",
        "air_temperature": 303.0,
        "process_temperature": 311.0,
        "rotational_speed": 1300,
        "torque": 62.0,
        "tool_wear": 195,
    },
    {
        "machine_id": "BATCH-H-02",
        "machine_type": "H",
        "air_temperature": 299.0,
        "process_temperature": 309.5,
        "rotational_speed": 1500,
        "torque": 38.0,
        "tool_wear": 225,
    },
]

TYPE_NAMES = {"L": "Faible / Low", "M": "Moyen / Medium", "H": "Élevé / High"}


def _response_detail(response: requests.Response) -> str:
    """Récupère un message d'erreur utile depuis une réponse HTTP."""
    try:
        body = response.json()
    except ValueError:
        body = response.text.strip()
    if isinstance(body, dict):
        return str(body.get("detail") or body)
    return str(body or f"HTTP {response.status_code}")


def _check_api(session: requests.Session, base_url: str, timeout: float) -> bool:
    """Vérifie que l'API répond avant de commencer à créer des diagnostics."""
    try:
        response = session.get(f"{base_url}/health", timeout=timeout)
        response.raise_for_status()
    except requests.ConnectionError:
        print(
            f"Erreur : l'API est inaccessible à {base_url}. "
            "Démarrez-la avec : python -m uvicorn src.api.main:app --reload",
            file=sys.stderr,
        )
        return False
    except requests.Timeout:
        print(f"Erreur : délai dépassé en contactant {base_url}/health.", file=sys.stderr)
        return False
    except requests.RequestException as exc:
        detail = _response_detail(response) if "response" in locals() else str(exc)
        print(f"Erreur : vérification de l'API impossible ({detail}).", file=sys.stderr)
        return False

    try:
        health = response.json()
    except ValueError:
        print("Erreur : l'API a renvoyé une réponse de santé invalide.", file=sys.stderr)
        return False

    if not health.get("ml_models_loaded", False):
        print(
            "Erreur : l'API répond, mais les modèles ML ne sont pas chargés. "
            "Générez les artefacts du modèle avant le seed batch.",
            file=sys.stderr,
        )
        return False

    dialect = health.get("database_dialect", "inconnu")
    print(f"API prête — base {dialect} — {len(SCENARIOS)} diagnostics à envoyer.\n")
    return True


def run_batch(base_url: str, timeout: float) -> int:
    """Envoie les scénarios et affiche un résumé des diagnostics obtenus."""
    base_url = base_url.rstrip("/")
    created: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []

    with requests.Session() as session:
        if not _check_api(session, base_url, timeout):
            return 1

        for index, scenario in enumerate(SCENARIOS, start=1):
            machine_id = scenario["machine_id"]
            type_code = scenario["machine_type"]
            machine_label = f"{machine_id} — Type {type_code} ({TYPE_NAMES[type_code]})"
            response: requests.Response | None = None
            try:
                response = session.post(
                    f"{base_url}/predict-and-diagnose",
                    json=scenario,
                    timeout=timeout,
                )
                response.raise_for_status()
                result = response.json()
            except requests.ConnectionError:
                message = f"API inaccessible pendant l'envoi à {machine_id}."
                print(f"[{index:02d}] ÉCHEC — {message}", file=sys.stderr)
                failures.append((machine_id, message))
                break
            except requests.Timeout:
                message = f"Délai dépassé pendant l'envoi à {machine_id}."
                print(f"[{index:02d}] ÉCHEC — {message}", file=sys.stderr)
                failures.append((machine_id, message))
                continue
            except requests.RequestException as exc:
                detail = _response_detail(response) if response is not None else str(exc)
                print(f"[{index:02d}] ÉCHEC — {machine_label} : {detail}", file=sys.stderr)
                failures.append((machine_id, detail))
                continue
            except ValueError as exc:
                message = f"Réponse JSON invalide pour {machine_id} : {exc}"
                print(f"[{index:02d}] ÉCHEC — {message}", file=sys.stderr)
                failures.append((machine_id, message))
                continue

            work_order = result.get("work_order")
            modes = ", ".join(result.get("suspected_modes") or []) or "aucun"
            work_order_summary = "aucun ordre"
            if work_order:
                work_order_summary = (
                    f"ordre {work_order.get('work_order_id', 'créé')} "
                    f"({work_order.get('status', 'statut inconnu')})"
                )

            row = {
                "machine": machine_label,
                "severity": result.get("severity", "inconnue"),
                "modes": modes,
                "work_order": work_order_summary,
            }
            created.append(row)
            print(
                f"[{index:02d}] OK — {machine_label} — "
                f"{row['severity']} — modes : {modes} — {work_order_summary}"
            )

    print("\nRésumé du lot")
    print(f"  Diagnostics créés : {len(created)} / {len(SCENARIOS)}")
    print(f"  Ordres générés     : {sum(1 for row in created if row['work_order'] != 'aucun ordre')}")
    if created:
        counts = Counter(row["severity"] for row in created)
        print("  Sévérités          : " + ", ".join(f"{key}={value}" for key, value in sorted(counts.items())))
    if failures:
        print(f"  Échecs             : {len(failures)}")
        for machine_id, message in failures:
            print(f"    - {machine_id} : {message}")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Envoie 10 relevés réalistes à l'API de maintenance prédictive."
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"URL de base de l'API (défaut : {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"Délai maximal par requête en secondes (défaut : {DEFAULT_TIMEOUT:g}).",
    )
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout doit être supérieur à zéro.")
    return run_batch(args.base_url, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
