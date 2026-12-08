"""Module de détection d'anomalies non supervisée avec Isolation Forest."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "anomaly_detector.joblib"


def train_anomaly_detector(
    X_train: pd.DataFrame,
    contamination: float = 0.034,
    n_estimators: int = 150,
    random_state: int = 42,
) -> IsolationForest:
    """Entraîne un modèle Isolation Forest sur les données d'entraînement.

    Args:
        X_train: Données d'entraînement prétraitées.
        contamination: Proportion estimée d'anomalies (3.39% dans AI4I 2020).
        n_estimators: Nombre d'arbres dans la forêt.
        random_state: Graine aléatoire pour la reproductibilité.

    Returns:
        Modèle IsolationForest ajusté.
    """
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train)
    return model


def predict_anomalies(
    model: IsolationForest,
    X: pd.DataFrame | np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Prédit les anomalies et calcule un score continu normalisé.

    Dans scikit-learn :
      - model.predict() renvoie 1 pour inlier (normal) et -1 pour outlier (anomalie).
      - model.decision_function() est négatif pour les anomalies, positif pour les inliers.

    Ici, nous convertissons pour une clarté métier :
      - is_anomaly : 1 pour anomalie, 0 pour normal.
      - anomaly_score : score continu dans [0, 1] où 1 = anomalie maximale.

    Returns:
        (is_anomaly, anomaly_score)
    """
    raw_preds = model.predict(X)
    # Convertit -1 (anomalie) en 1, et 1 (normal) en 0
    is_anomaly = np.where(raw_preds == -1, 1, 0)

    # decision_function : plus la valeur est faible (négative), plus c'est anormal
    decision = model.decision_function(X)
    # Transformation sigmoïde inversée pour mapper dans [0, 1] de manière continue
    # Un score > 0.5 correspond globalement à la zone anormale
    anomaly_score = 1.0 / (1.0 + np.exp(decision * 5.0))

    return is_anomaly, anomaly_score


def evaluate_anomaly_detector(
    model: IsolationForest,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Évalue la capacité d'Isolation Forest à capturer les pannes réelles sur le jeu de test.

    Même si l'algorithme est non supervisé (il n'a pas vu y_train à l'entraînement),
    cette fonction compare ses prédictions aux vraies pannes du jeu de test.
    """
    is_anomaly, _ = predict_anomalies(model, X_test)
    y_true = y_test.values.ravel()

    recall = float(recall_score(y_true, is_anomaly, zero_division=0))
    precision = float(precision_score(y_true, is_anomaly, zero_division=0))
    f1 = float(f1_score(y_true, is_anomaly, zero_division=0))

    cm = confusion_matrix(y_true, is_anomaly)

    print("\n=== Évaluation Isolation Forest (non supervisé) sur Test Set (2 000 lignes) ===")
    print(f"Rappel (Recall)     : {recall:.2%}  (capacité à intercepter les vraies pannes)")
    print(f"Précision           : {precision:.2%}  (proportion de vraies pannes parmi les alertes)")
    print(f"F1-score            : {f1:.4f}")
    print("\nMatrice de confusion :")
    print(f"  [TN={cm[0, 0]:4d} | FP={cm[0, 1]:4d}]  (Normal)")
    print(f"  [FN={cm[1, 0]:4d} | TP={cm[1, 1]:4d}]  (Panne)")
    print(f"\nTotal alertes anomalies émises : {is_anomaly.sum()} sur {len(y_true)} machines.")

    return {
        "recall": recall,
        "precision": precision,
        "f1_score": f1,
        "true_positives": int(cm[1, 1]),
        "false_positives": int(cm[0, 1]),
        "false_negatives": int(cm[1, 0]),
        "true_negatives": int(cm[0, 0]),
    }


def run_anomaly_detection_pipeline(
    data_dir: Path = PROCESSED_DATA_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    contamination: float = 0.034,
    random_state: int = 42,
) -> Tuple[IsolationForest, dict[str, float]]:
    """Charge les données traitées, entraîne Isolation Forest et le sauvegarde."""
    print("1. Chargement des données prétraitées...")
    X_train_path = data_dir / "X_train.csv"
    X_test_path = data_dir / "X_test.csv"
    y_test_path = data_dir / "y_test.csv"

    if not (X_train_path.exists() and X_test_path.exists() and y_test_path.exists()):
        raise FileNotFoundError(
            f"Fichiers prétraités introuvables dans {data_dir}. Exécutez d'abord src/ml/preprocessing.py."
        )

    X_train = pd.read_csv(X_train_path)
    X_test = pd.read_csv(X_test_path)
    y_test = pd.read_csv(y_test_path)

    print(f"   Train : {X_train.shape}, Test : {X_test.shape}")
    print(f"2. Entraînement d'Isolation Forest (contamination={contamination:.1%})...")
    model = train_anomaly_detector(
        X_train=X_train,
        contamination=contamination,
        random_state=random_state,
    )

    print("3. Évaluation sur le jeu de test...")
    metrics = evaluate_anomaly_detector(model, X_test, y_test)

    print(f"4. Sauvegarde du modèle dans {model_path}...")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print("   Modèle d'anomalie sauvegardé avec succès.")

    return model, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne et évalue le détecteur d'anomalies Isolation Forest.")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR, help="Dossier contenant les CSV traités.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Chemin de sauvegarde du modèle .joblib.")
    parser.add_argument("--contamination", type=float, default=0.034, help="Proportion estimée d'anomalies.")
    args = parser.parse_args()

    run_anomaly_detection_pipeline(
        data_dir=args.data_dir,
        model_path=args.model_path,
        contamination=args.contamination,
    )


if __name__ == "__main__":
    main()
