"""Module d'entraînement, de comparaison et d'évaluation des modèles de classification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_CLASSIFIER_PATH = MODELS_DIR / "classifier.joblib"
DEFAULT_METRICS_PATH = MODELS_DIR / "metrics_summary.json"


def get_candidate_models(scale_pos_weight: float = 28.52) -> Dict[str, Any]:
    """Retourne le dictionnaire des 3 modèles candidats avec gestion du déséquilibre."""
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }


def perform_cross_validation(
    models: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Exécute une Stratified 5-Fold Cross-Validation sur le jeu d'entraînement."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_results: Dict[str, Dict[str, float]] = {}

    print(f"\n=== Validation Croisée Stratifiée ({n_splits} plis) sur l'ensemble d'entraînement ===")

    for name, model in models.items():
        recalls, precisions, f1s, roc_aucs, pr_aucs = [], [], [], [], []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            # Clone ou ré-instancie le modèle pour le pli
            model_fold = model.__class__(**model.get_params())
            model_fold.fit(X_tr, y_tr.values.ravel())

            y_pred = model_fold.predict(X_val)
            y_proba = model_fold.predict_proba(X_val)[:, 1]

            recalls.append(recall_score(y_val, y_pred, zero_division=0))
            precisions.append(precision_score(y_val, y_pred, zero_division=0))
            f1s.append(f1_score(y_val, y_pred, zero_division=0))
            roc_aucs.append(roc_auc_score(y_val, y_proba))
            pr_aucs.append(average_precision_score(y_val, y_proba))

        cv_results[name] = {
            "recall_mean": float(np.mean(recalls)),
            "recall_std": float(np.std(recalls)),
            "precision_mean": float(np.mean(precisions)),
            "precision_std": float(np.std(precisions)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s)),
            "roc_auc_mean": float(np.mean(roc_aucs)),
            "roc_auc_std": float(np.std(roc_aucs)),
            "pr_auc_mean": float(np.mean(pr_aucs)),
            "pr_auc_std": float(np.std(pr_aucs)),
        }

        print(
            f"[{name:19s}] Recall: {np.mean(recalls):.2%} ± {np.std(recalls):.2%} | "
            f"Precision: {np.mean(precisions):.2%} ± {np.std(precisions):.2%} | "
            f"F1: {np.mean(f1s):.4f} | ROC-AUC: {np.mean(roc_aucs):.4f}"
        )

    return cv_results


def evaluate_on_test_set(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    modes_test: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    """Évalue le modèle retenu sur le jeu de test indépendant et analyse les modes de panne."""
    y_true = y_test.values.ravel()
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    test_metrics = {
        "accuracy": float((tp + tn) / len(y_true)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
    }

    print("\n=== Évaluation Finale sur Holdout Test Set (2 000 lignes) ===")
    print(f"Rappel (Recall)     : {test_metrics['recall']:.2%} ({tp}/{tp + fn} pannes détectées)")
    print(f"Précision           : {test_metrics['precision']:.2%} ({tp}/{tp + fp} vraies alertes)")
    print(f"F1-score            : {test_metrics['f1_score']:.4f}")
    print(f"ROC-AUC             : {test_metrics['roc_auc']:.4f}")
    print(f"PR-AUC              : {test_metrics['pr_auc']:.4f}")
    print("\nMatrice de confusion :")
    print(f"  [TN={tn:4d} | FP={fp:4d}]  (Machines normales)")
    print(f"  [FN={fn:4d} | TP={tp:4d}]  (Machines en panne)")

    # Analyse détaillée par mode de panne (HDF, PWF, OSF, TWF, RNF)
    if modes_test is not None:
        modes_breakdown: Dict[str, Dict[str, Any]] = {}
        print("\n=== Taux de détection par Mode de Panne spécifique sur Test Set ===")
        for mode in modes_test.columns:
            mode_mask = modes_test[mode] == 1
            mode_total = int(mode_mask.sum())
            if mode_total > 0:
                mode_detected = int((y_pred[mode_mask] == 1).sum())
                mode_recall = float(mode_detected / mode_total)
                modes_breakdown[mode] = {
                    "total": mode_total,
                    "detected": mode_detected,
                    "recall": mode_recall,
                }
                print(f"  Mode {mode:4s} : {mode_detected:2d} / {mode_total:2d} pannes détectées ({mode_recall:.1%})")
        test_metrics["failure_modes_breakdown"] = modes_breakdown

    return test_metrics


def extract_feature_importance(model: Any, feature_names: list[str]) -> Dict[str, float]:
    """Extrait et classe les importances des variables explicatives."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return {}

    ranked = sorted(
        zip(feature_names, [float(x) for x in importances]),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return {name: round(val, 4) for name, val in ranked}


def predict_failure_risk(
    model: Any,
    X: pd.DataFrame | np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interface unifiée pour prédire la décision binaire et la probabilité de panne."""
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]
    return predictions, probabilities


def run_training_pipeline(
    data_dir: Path = PROCESSED_DATA_DIR,
    model_output_path: Path = DEFAULT_CLASSIFIER_PATH,
    metrics_output_path: Path = DEFAULT_METRICS_PATH,
) -> Tuple[Any, Dict[str, Any]]:
    """Pipeline complet : CV 5-Fold, sélection du meilleur modèle, test et sauvegarde."""
    print("1. Chargement des données prétraitées...")
    X_train = pd.read_csv(data_dir / "X_train.csv")
    y_train = pd.read_csv(data_dir / "y_train.csv")["Machine failure"]
    X_test = pd.read_csv(data_dir / "X_test.csv")
    y_test = pd.read_csv(data_dir / "y_test.csv")["Machine failure"]

    modes_path = data_dir / "failure_modes_test.csv"
    modes_test = pd.read_csv(modes_path) if modes_path.exists() else None

    # Ratio de déséquilibre calculé pour XGBoost
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = float(n_neg / n_pos)

    models = get_candidate_models(scale_pos_weight=scale_pos_weight)

    # 2. Validation croisée stratifiée
    cv_results = perform_cross_validation(models, X_train, y_train)

    # 3. Sélection du meilleur modèle basé sur le F1-Score moyen en CV
    best_model_name = max(cv_results, key=lambda k: cv_results[k]["f1_mean"])
    print(f"\n=> Modèle sélectionné : '{best_model_name}' (Meilleur F1-Score en CV: {cv_results[best_model_name]['f1_mean']:.4f})")

    # 4. Entraînement final du meilleur modèle sur TOUT le jeu d'entraînement (8 000 lignes)
    best_model = models[best_model_name]
    best_model.fit(X_train, y_train.values.ravel())

    # 5. Évaluation finale impartiale sur le jeu de test scellé (2 000 lignes)
    test_metrics = evaluate_on_test_set(best_model, X_test, y_test, modes_test=modes_test)

    # 6. Extraction de l'importance des variables
    feature_importance = extract_feature_importance(best_model, list(X_train.columns))
    print("\n=== Top 5 Variables Explicatives les plus influentes ===")
    for idx, (f_name, imp) in enumerate(list(feature_importance.items())[:5], 1):
        print(f"  {idx}. {f_name:20s} (Importance: {imp:.4f})")

    # 7. Sauvegarde des artefacts
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_output_path)
    print(f"\nMeilleur modèle sauvegardé dans : {model_output_path}")

    summary_data = {
        "best_model_name": best_model_name,
        "cross_validation_5_fold": cv_results,
        "holdout_test_metrics": test_metrics,
        "feature_importance": feature_importance,
    }
    with open(metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)
    print(f"Rapport de métriques sauvegardé dans : {metrics_output_path}")

    return best_model, summary_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne et compare les modèles de prédiction de panne.")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR, help="Dossier des CSV traités.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_CLASSIFIER_PATH, help="Chemin du modèle .joblib.")
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH, help="Chemin du rapport JSON.")
    args = parser.parse_args()

    run_training_pipeline(
        data_dir=args.data_dir,
        model_output_path=args.model_path,
        metrics_output_path=args.metrics_path,
    )


if __name__ == "__main__":
    main()
