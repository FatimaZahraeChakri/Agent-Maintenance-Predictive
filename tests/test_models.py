"""Tests unitaires automatisés pour les modèles de Machine Learning."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.ml.anomaly_detection import (
    DEFAULT_MODEL_PATH as ANOMALY_MODEL_PATH,
    predict_anomalies,
    train_anomaly_detector,
)
from src.ml.train import (
    DEFAULT_CLASSIFIER_PATH,
    DEFAULT_METRICS_PATH,
    predict_failure_risk,
    run_training_pipeline,
)

PROCESSED_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


@pytest.fixture
def sample_features() -> pd.DataFrame:
    """Fixture retournant un échantillon synthétique avec les 11 variables prétraitées."""
    columns = [
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear",
        "Temp_diff",
        "Power_W",
        "Wear_Torque",
        "Type_H",
        "Type_L",
        "Type_M",
    ]
    data = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # normal
        [2.5, 3.0, -1.5, 2.8, 2.2, 1.5, 1.8, 3.2, 0.0, 1.0, 0.0],  # valeurs extrêmes (panne probable)
        [-0.5, -0.4, 0.2, -0.3, -0.8, -0.1, -0.2, -0.6, 1.0, 0.0, 0.0],  # normal
    ]
    return pd.DataFrame(data, columns=columns)


def test_anomaly_detector_predictions(sample_features: pd.DataFrame) -> None:
    """Vérifie que l'Isolation Forest renvoie des labels 0/1 et des scores continus dans [0, 1]."""
    # Entraîne un détecteur rapide
    model = train_anomaly_detector(sample_features, contamination=0.33, random_state=42)
    is_anomaly, scores = predict_anomalies(model, sample_features)

    assert len(is_anomaly) == len(sample_features)
    assert len(scores) == len(sample_features)
    # Les labels doivent être uniquement 0 ou 1
    assert set(np.unique(is_anomaly)).issubset({0, 1})
    # Les scores doivent être rigoureusement bornés dans [0, 1]
    assert np.all(scores >= 0.0) and np.all(scores <= 1.0)


def test_classifier_probabilities(sample_features: pd.DataFrame) -> None:
    """Vérifie que le classifieur retourne des prédictions binaires et des probabilités valides."""
    # Simulation rapide d'un modèle Random Forest
    from sklearn.ensemble import RandomForestClassifier

    clf = RandomForestClassifier(n_estimators=10, random_state=42)
    y_dummy = np.array([0, 1, 0])
    clf.fit(sample_features, y_dummy)

    preds, probas = predict_failure_risk(clf, sample_features)

    assert len(preds) == len(sample_features)
    assert set(np.unique(preds)).issubset({0, 1})
    assert np.all(probas >= 0.0) and np.all(probas <= 1.0)


def test_models_persisted_and_loadable(tmp_path: Path) -> None:
    """Vérifie que les pipelines sauvegardent des modèles .joblib rechargeables."""
    if not (PROCESSED_DATA_DIR / "X_train.csv").exists():
        pytest.skip("Données prétraitées non encore générées.")

    model_path = tmp_path / "test_classifier.joblib"
    metrics_path = tmp_path / "test_metrics.json"

    best_model, summary = run_training_pipeline(
        data_dir=PROCESSED_DATA_DIR,
        model_output_path=model_path,
        metrics_output_path=metrics_path,
    )

    assert model_path.exists()
    assert metrics_path.exists()

    # Rechargement et prédiction
    loaded = joblib.load(model_path)
    sample = pd.read_csv(PROCESSED_DATA_DIR / "X_test.csv").iloc[:5]
    preds, probas = predict_failure_risk(loaded, sample)

    assert len(preds) == 5
    assert len(probas) == 5
    assert summary["best_model_name"] in ["Random Forest", "XGBoost", "Logistic Regression"]


def test_full_inference_pipeline_raw_to_prediction() -> None:
    """Test d'intégration bout en bout : Observation brute -> Preprocessor -> Modèles ML."""
    models_dir = Path(__file__).resolve().parents[1] / "models"
    preprocessor_path = models_dir / "preprocessor.joblib"
    classifier_path = models_dir / "classifier.joblib"
    anomaly_path = models_dir / "anomaly_detector.joblib"

    if not (preprocessor_path.exists() and classifier_path.exists() and anomaly_path.exists()):
        pytest.skip("Modèles non encore tous générés dans models/.")

    preprocessor = joblib.load(preprocessor_path)
    classifier = joblib.load(classifier_path)
    anomaly_detector = joblib.load(anomaly_path)

    # Donnée brute telle qu'envoyée par un capteur
    raw_input = pd.DataFrame(
        [
            {
                "Type": "L",
                "Air temperature": 300.0,
                "Process temperature": 310.0,
                "Rotational speed": 1500,
                "Torque": 40.0,
                "Tool wear": 100,
            }
        ]
    )

    from src.ml.preprocessing import get_feature_names

    # 1. Prétraitement
    processed_array = preprocessor.transform(raw_input)
    feature_names = get_feature_names(preprocessor)
    processed_df = pd.DataFrame(processed_array, columns=feature_names)
    assert processed_df.shape == (1, 11)

    # 2. Détection d'anomalie
    is_anomaly, anomaly_score = predict_anomalies(anomaly_detector, processed_df)
    assert is_anomaly[0] in [0, 1]
    assert 0.0 <= anomaly_score[0] <= 1.0

    # 3. Prédiction de risque de panne
    is_failure, failure_prob = predict_failure_risk(classifier, processed_df)
    assert is_failure[0] in [0, 1]
    assert 0.0 <= failure_prob[0] <= 1.0
