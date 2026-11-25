"""Tests unitaires automatisés pour le module de prétraitement."""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.ml.preprocessing import (
    ALL_NUMERICAL_FEATURES,
    ENGINEERED_NUMERICAL_FEATURES,
    RAW_CATEGORICAL_FEATURES,
    RAW_DATA_PATH,
    RAW_NUMERICAL_FEATURES,
    PhysicsFeatureEngineer,
    build_preprocessor,
    load_raw_data,
    run_preprocessing_pipeline,
    split_data,
)


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Fixture retournant un échantillon représentatif de données brutes."""
    return pd.DataFrame(
        {
            "UID": list(range(1, 11)),
            "Product ID": ["M1", "L1", "H1", "L2", "M2", "L3", "L4", "M3", "H2", "M4"],
            "Type": ["M", "L", "H", "L", "M", "L", "L", "M", "H", "M"],
            "Air temperature": [298.1, 298.2, 298.1, 298.2, 298.2, 298.3, 298.4, 298.1, 298.5, 298.6],
            "Process temperature": [308.6, 308.7, 308.5, 308.6, 308.7, 308.8, 308.9, 308.6, 309.0, 309.1],
            "Rotational speed": [1551, 1408, 1498, 1433, 1408, 1500, 1420, 1600, 1450, 1520],
            "Torque": [42.8, 46.3, 49.4, 39.5, 40.0, 41.0, 45.0, 38.0, 42.0, 40.5],
            "Tool wear": [0, 3, 5, 7, 9, 12, 15, 18, 20, 25],
            "Machine failure": [0, 0, 1, 0, 0, 0, 0, 1, 0, 0],
            "TWF": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "HDF": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "PWF": [0, 0, 1, 0, 0, 0, 0, 1, 0, 0],
            "OSF": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "RNF": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        }
    )


def test_physics_feature_engineer(sample_raw_df: pd.DataFrame) -> None:
    """Vérifie l'exactitude des calculs de feature engineering physique."""
    engineer = PhysicsFeatureEngineer()
    engineered = engineer.transform(sample_raw_df)

    # 1. Vérification de Temp_diff
    expected_temp_diff = sample_raw_df["Process temperature"] - sample_raw_df["Air temperature"]
    np.testing.assert_allclose(engineered["Temp_diff"], expected_temp_diff)

    # 2. Vérification de Power_W = Torque * (Rotational speed * 2 * pi / 60)
    expected_power = sample_raw_df["Torque"] * (sample_raw_df["Rotational speed"] * 2 * np.pi / 60.0)
    np.testing.assert_allclose(engineered["Power_W"], expected_power)

    # 3. Vérification de Wear_Torque = Tool wear * Torque
    expected_wear_torque = sample_raw_df["Tool wear"] * sample_raw_df["Torque"]
    np.testing.assert_allclose(engineered["Wear_Torque"], expected_wear_torque)


def test_no_data_leakage_in_features(sample_raw_df: pd.DataFrame) -> None:
    """Vérifie que les identifiants et les cibles de panne ne sont jamais dans X."""
    X_train, X_test, y_train, y_test, modes_test = split_data(sample_raw_df, test_size=0.4, random_state=42)

    forbidden_cols = ["UID", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]
    for col in forbidden_cols:
        assert col not in X_train.columns
        assert col not in X_test.columns

    # Vérification que X ne contient que les variables brutes déclarées
    expected_cols = set(RAW_CATEGORICAL_FEATURES + RAW_NUMERICAL_FEATURES)
    assert set(X_train.columns) == expected_cols


def test_stratification_ratio() -> None:
    """Vérifie que la séparation train/test préserve strictement la proportion de pannes."""
    if not RAW_DATA_PATH.exists():
        pytest.skip("Dataset brut non téléchargé.")

    df = load_raw_data(RAW_DATA_PATH)
    X_train, X_test, y_train, y_test, _ = split_data(df, test_size=0.2, random_state=42)

    global_rate = df["Machine failure"].mean()
    train_rate = y_train.mean()
    test_rate = y_test.mean()

    # Le taux doit être identique à moins de 0.1% près
    assert abs(train_rate - global_rate) < 0.001
    assert abs(test_rate - global_rate) < 0.001
    assert len(X_train) == 8000
    assert len(X_test) == 2000


def test_preprocessor_fit_transform() -> None:
    """Vérifie que le préprocesseur produit des données standardisées (moyenne ~ 0, écart-type ~ 1 sur train)."""
    if not RAW_DATA_PATH.exists():
        pytest.skip("Dataset brut non téléchargé.")

    df = load_raw_data(RAW_DATA_PATH)
    X_train, X_test, _, _, _ = split_data(df, test_size=0.2, random_state=42)

    preprocessor = build_preprocessor()
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    # 8 features numériques standardisées + 3 features Type (L, M, H) = 11 colonnes
    assert X_train_trans.shape == (8000, 11)
    assert X_test_trans.shape == (2000, 11)

    # Sur les 8 premières colonnes (numériques), la moyenne d'entraînement doit être ~0 et std ~1
    means = np.mean(X_train_trans[:, :8], axis=0)
    stds = np.std(X_train_trans[:, :8], axis=0)
    np.testing.assert_allclose(means, 0.0, atol=1e-5)
    np.testing.assert_allclose(stds, 1.0, atol=1e-5)


def test_preprocessor_handles_missing_values() -> None:
    """Vérifie que le préprocesseur gère les valeurs manquantes sans planter (robustesse)."""
    df_missing = pd.DataFrame(
        {
            "Type": ["L", np.nan, "H"],
            "Air temperature": [300.0, np.nan, 298.0],
            "Process temperature": [310.0, 309.0, np.nan],
            "Rotational speed": [1500, np.nan, 1400],
            "Torque": [np.nan, 40.0, 45.0],
            "Tool wear": [50, 60, np.nan],
        }
    )
    preprocessor = build_preprocessor()
    # Fit sur un jeu minimal sans NaN
    df_fit = pd.DataFrame(
        {
            "Type": ["L", "M", "H"],
            "Air temperature": [300.0, 299.0, 298.0],
            "Process temperature": [310.0, 309.0, 308.0],
            "Rotational speed": [1500, 1450, 1400],
            "Torque": [40.0, 42.0, 45.0],
            "Tool wear": [50, 60, 70],
        }
    )
    preprocessor.fit(df_fit)
    # Transforme avec NaN -> ne doit pas lever d'erreur ni produire de NaN grâce aux SimpleImputer
    out = preprocessor.transform(df_missing)
    assert not np.isnan(out).any()
    assert out.shape == (3, 11)


def test_full_pipeline_artifacts_generation(tmp_path: Path) -> None:
    """Vérifie l'exécution de bout en bout et la sérialisation / désérialisation du préprocesseur."""
    if not RAW_DATA_PATH.exists():
        pytest.skip("Dataset brut non téléchargé.")

    model_path = tmp_path / "test_preprocessor.joblib"
    X_train_df, X_test_df, y_train, y_test = run_preprocessing_pipeline(
        raw_data_path=RAW_DATA_PATH,
        output_dir=tmp_path,
        model_output_path=model_path,
    )

    # Vérification des fichiers générés
    assert (tmp_path / "X_train.csv").exists()
    assert (tmp_path / "X_test.csv").exists()
    assert (tmp_path / "y_train.csv").exists()
    assert (tmp_path / "y_test.csv").exists()
    assert (tmp_path / "failure_modes_test.csv").exists()
    assert model_path.exists()

    # Rechargement du préprocesseur sauvegardé avec joblib
    loaded_preprocessor = joblib.load(model_path)
    sample_input = pd.DataFrame(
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
    transformed = loaded_preprocessor.transform(sample_input)
    assert transformed.shape == (1, 11)

