"""Module de prétraitement et d'ingénierie des variables pour AI4I 2020."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Chemins par défaut
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"

# Définition des colonnes
DROP_COLUMNS = ["UID", "Product ID"]
TARGET_COLUMN = "Machine failure"
FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

RAW_NUMERICAL_FEATURES = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]
RAW_CATEGORICAL_FEATURES = ["Type"]

ENGINEERED_NUMERICAL_FEATURES = [
    "Temp_diff",
    "Power_W",
    "Wear_Torque",
]

ALL_NUMERICAL_FEATURES = RAW_NUMERICAL_FEATURES + ENGINEERED_NUMERICAL_FEATURES


class PhysicsFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transformateur Scikit-learn calculant des grandeurs physiques dérivées.

    - Temp_diff : écart de température (K) = Process temperature - Air temperature.
    - Power_W : puissance mécanique (W) = Couple (N·m) × vitesse angulaire (rad/s).
    - Wear_Torque : contrainte mécanique (min·N·m) = Tool wear × Torque.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> PhysicsFeatureEngineer:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        # Écart thermique (dissipation thermique / mode HDF)
        X_out["Temp_diff"] = X_out["Process temperature"] - X_out["Air temperature"]
        # Puissance mécanique en Watts : P = C * omega, omega = speed * 2*pi / 60
        omega = X_out["Rotational speed"] * (2 * np.pi / 60.0)
        X_out["Power_W"] = X_out["Torque"] * omega
        # Contrainte d'usure combinée (mode OSF)
        X_out["Wear_Torque"] = X_out["Tool wear"] * X_out["Torque"]
        return X_out


def build_preprocessor() -> Pipeline:
    """Construit la chaîne de prétraitement complète (Feature Engineering + Encodage + Normalisation)."""
    numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, ALL_NUMERICAL_FEATURES),
            ("cat", categorical_transformer, RAW_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    full_pipeline = Pipeline(
        steps=[
            ("physics", PhysicsFeatureEngineer()),
            ("col_transform", column_transformer),
        ]
    )
    return full_pipeline


def get_feature_names(fitted_preprocessor: Pipeline) -> list[str]:
    """Extrait les noms des colonnes après transformation par le ColumnTransformer."""
    col_transform: ColumnTransformer = fitted_preprocessor.named_steps["col_transform"]
    feature_names = []

    # Features numériques
    feature_names.extend(ALL_NUMERICAL_FEATURES)

    # Features catégorielles encodées
    cat_pipeline: Pipeline = col_transform.named_transformers_["cat"]
    ohe: OneHotEncoder = cat_pipeline.named_steps["onehot"]
    cat_features = ohe.get_feature_names_out(RAW_CATEGORICAL_FEATURES).tolist()
    feature_names.extend(cat_features)

    return feature_names


def load_raw_data(data_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Charge le fichier CSV brut et vérifie la présence des colonnes requises."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Fichier brut introuvable : {data_path}. Lancez d'abord download_data.py."
        )
    df = pd.read_csv(data_path)
    required = set(DROP_COLUMNS + [TARGET_COLUMN] + FAILURE_MODE_COLUMNS + RAW_NUMERICAL_FEATURES + RAW_CATEGORICAL_FEATURES)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans {data_path} : {missing}")
    return df


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Sépare les données en ensembles d'entraînement et de test de manière stratifiée.

    Retourne :
        X_train, X_test (uniquement les variables explicatives brutes)
        y_train, y_test (la cible Machine failure)
        failure_modes_test (modes de panne du jeu de test pour diagnostic ultérieur)
    """
    feature_cols = RAW_CATEGORICAL_FEATURES + RAW_NUMERICAL_FEATURES
    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].copy()
    modes = df[FAILURE_MODE_COLUMNS].copy()

    # Stratification sur la cible 'Machine failure' pour préserver le ratio de 3.39%
    X_train, X_test, y_train, y_test, _, modes_test = train_test_split(
        X,
        y,
        modes,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test, modes_test


def run_preprocessing_pipeline(
    raw_data_path: Path = RAW_DATA_PATH,
    output_dir: Path = PROCESSED_DATA_DIR,
    model_output_path: Path = PREPROCESSOR_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Exécute l'intégralité du pipeline de prétraitement et sauvegarde les résultats."""
    print("1. Chargement des données brutes...")
    df = load_raw_data(raw_data_path)
    print(f"   Données chargées : {df.shape[0]} lignes × {df.shape[1]} colonnes.")

    print(f"2. Découpe stratifiée train/test ({int((1-test_size)*100)}% / {int(test_size*100)}%)...")
    X_train_raw, X_test_raw, y_train, y_test, modes_test = split_data(
        df, test_size=test_size, random_state=random_state
    )
    print(f"   Train : {len(X_train_raw)} lignes (taux panne : {y_train.mean():.2%})")
    print(f"   Test  : {len(X_test_raw)} lignes (taux panne : {y_test.mean():.2%})")

    print("3. Ajustement du préprocesseur (fit) UNIQUEMENT sur X_train...")
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train_raw)

    print("4. Transformation de X_train et X_test...")
    X_train_trans = preprocessor.transform(X_train_raw)
    X_test_trans = preprocessor.transform(X_test_raw)

    feature_names = get_feature_names(preprocessor)
    print(f"   Variables finales ({len(feature_names)}) : {feature_names}")

    X_train_df = pd.DataFrame(X_train_trans, columns=feature_names, index=X_train_raw.index)
    X_test_df = pd.DataFrame(X_test_trans, columns=feature_names, index=X_test_raw.index)

    print("5. Sauvegarde des données prétraitées et du préprocesseur...")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_output_path.parent.mkdir(parents=True, exist_ok=True)

    X_train_df.to_csv(output_dir / "X_train.csv", index=False)
    X_test_df.to_csv(output_dir / "X_test.csv", index=False)
    y_train.to_frame().to_csv(output_dir / "y_train.csv", index=False)
    y_test.to_frame().to_csv(output_dir / "y_test.csv", index=False)
    modes_test.to_csv(output_dir / "failure_modes_test.csv", index=False)

    joblib.dump(preprocessor, model_output_path)
    print(f"   Artefacts sauvegardés dans {output_dir}/")
    print(f"   Préprocesseur sauvegardé dans {model_output_path}")

    return X_train_df, X_test_df, y_train, y_test


if __name__ == "__main__":
    import sys
    # Assure que la racine du projet est dans sys.path pour sérialiser avec le nom de package src.ml
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    import src.ml.preprocessing as prep_mod
    parser = argparse.ArgumentParser(description="Pipeline de prétraitement des données AI4I 2020.")
    parser.add_argument("--data-path", type=Path, default=RAW_DATA_PATH, help="Chemin du CSV brut.")
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DATA_DIR, help="Dossier de sortie.")
    parser.add_argument("--model-path", type=Path, default=PREPROCESSOR_PATH, help="Chemin du préprocesseur .joblib.")
    args = parser.parse_args()

    prep_mod.run_preprocessing_pipeline(
        raw_data_path=args.data_path,
        output_dir=args.output_dir,
        model_output_path=args.model_path,
    )

