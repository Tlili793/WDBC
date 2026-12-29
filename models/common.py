"""Shared data split, CV folds, metrics and MLflow logging for all models."""
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import skops.io as sio
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, fbeta_score, make_scorer,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

MODEL_DIR = Path(__file__).resolve().parent
ROOT = MODEL_DIR.parent
sys.path.append(str(ROOT))
from data.load_data import load_data  # noqa: E402

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
SCORING = {
    "malignant_recall": "recall",
    "malignant_precision": make_scorer(precision_score, zero_division=0),
    "malignant_f1": "f1",
    "malignant_f2": make_scorer(fbeta_score, beta=2),
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
}


def load_split():
    """Same split as the ANN. 1 = malignant, 0 = benign."""
    X, y = load_data()
    y = (np.asarray(y).ravel() == "M").astype(int)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def start_experiment(name):
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns.db'}")
    mlflow.set_experiment(f"WDBC_{name}_Optimization")


def grid_search(pipeline, grid, X, y):
    """Tune by F2 and log every candidate as a nested run."""
    search = GridSearchCV(pipeline, grid, scoring=SCORING,
                          refit="malignant_f2", cv=CV, n_jobs=-1)
    search.fit(X, y)
    r = search.cv_results_
    for i, params in enumerate(r["params"]):
        with mlflow.start_run(run_name=f"Candidate_{i + 1:03}", nested=True):
            mlflow.log_params({k.replace("model__", ""): v for k, v in params.items()})
            for m in SCORING:
                mlflow.log_metrics({
                    f"cv_mean_{m}": float(r[f"mean_test_{m}"][i]),
                    f"cv_std_{m}": float(r[f"std_test_{m}"][i]),
                })
    mlflow.log_params({f"best_{k.replace('model__', '')}": v
                       for k, v in search.best_params_.items()})
    mlflow.log_metrics({f"best_cv_{m}": float(r[f"mean_test_{m}"][search.best_index_])
                        for m in SCORING})
    print("Best parameters:", search.best_params_)
    print(f"Best CV F2: {search.best_score_:.4f}")
    return search.best_estimator_


def log_test(y_test, y_pred, y_score):
    metrics = {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_malignant_recall": recall_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred, zero_division=0),
        "test_f1": f1_score(y_test, y_pred),
        "test_f2": fbeta_score(y_test, y_pred, beta=2),
        "test_roc_auc": roc_auc_score(y_test, y_score),
    }
    mlflow.log_metrics(metrics)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    mlflow.log_dict({"labels": ["B", "M"], "confusion_matrix": cm.tolist()},
                    "confusion_matrix.json")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print(cm)


def save_model(model, name, obj=None):
    """Save with joblib (obj, if given) and log the model to MLflow."""
    joblib.dump(model if obj is None else obj, MODEL_DIR / f"breast_cancer_{name}.joblib")
    # Trusting these types is safe only because we trained this model ourselves.
    trusted = sio.get_untrusted_types(data=sio.dumps(model))
    mlflow.sklearn.log_model(model, name=f"best_{name}_model",
                             skops_trusted_types=trusted)
