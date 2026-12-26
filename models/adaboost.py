import sys
from pathlib import Path

import joblib
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.ensemble import AdaBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    make_scorer, accuracy_score, precision_score, recall_score, f1_score,
    fbeta_score, roc_auc_score, classification_report, confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

sys.path.append(str(Path(__file__).resolve().parent.parent))
from data.load_data import load_data

# 1. Same data and split as the ANN ('M' = malignant)
X, y = load_data()
y = np.asarray(y).ravel()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. Pipeline (no scaler: tree splits don't depend on feature scale)
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", AdaBoostClassifier(random_state=42)),
])

# 3. Same folds and scorers as the ANN
param_grid = {
    "model__n_estimators": [50, 100, 200, 400],
    "model__learning_rate": [0.03, 0.1, 0.5, 1.0],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "malignant_recall": make_scorer(recall_score, pos_label="M"),
    "malignant_precision": make_scorer(precision_score, pos_label="M", zero_division=0),
    "malignant_f1": make_scorer(f1_score, pos_label="M"),
    "malignant_f2": make_scorer(fbeta_score, beta=2, pos_label="M"),
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
}
search = GridSearchCV(
    pipeline, param_grid, scoring=scoring, refit="malignant_f2", cv=cv, n_jobs=-1
)

# 4. Train and log to the same experiment as the ANN
mlflow.set_tracking_uri("sqlite:///mlruns.db")
mlflow.set_experiment("WDBC_ANN_Optimization")

with mlflow.start_run(run_name="AdaBoost_Grid_Search"):
    mlflow.log_params({
        "search_method": "GridSearchCV", "cv_folds": 5,
        "refit_metric": "malignant_f2", "test_size": 0.2, "random_state": 42,
    })
    search.fit(X_train, y_train)
    results = search.cv_results_

    for i, params in enumerate(results["params"]):
        with mlflow.start_run(run_name=f"AdaBoost_Candidate_{i + 1:03}", nested=True):
            mlflow.log_params({k.replace("model__", ""): v for k, v in params.items()})
            mlflow.log_param("candidate_rank", int(results["rank_test_malignant_f2"][i]))
            for m in scoring:
                mlflow.log_metrics({
                    f"cv_mean_{m}": float(results[f"mean_test_{m}"][i]),
                    f"cv_std_{m}": float(results[f"std_test_{m}"][i]),
                })

    model = search.best_estimator_
    mlflow.log_params({
        f"best_{k.replace('model__', '')}": v for k, v in search.best_params_.items()
    })
    mlflow.log_metric("best_cv_malignant_f2", float(search.best_score_))

    # 5. Test evaluation
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, list(model.classes_).index("M")]
    test_metrics = {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_malignant_recall": recall_score(y_test, y_pred, pos_label="M"),
        "test_precision": precision_score(y_test, y_pred, pos_label="M", zero_division=0),
        "test_f1": f1_score(y_test, y_pred, pos_label="M"),
        "test_f2": fbeta_score(y_test, y_pred, beta=2, pos_label="M"),
        "test_roc_auc": roc_auc_score(y_test == "M", y_prob),
    }
    mlflow.log_metrics(test_metrics)
    mlflow.log_dict(
        classification_report(y_test, y_pred, output_dict=True),
        "classification_report.json",
    )
    cm = confusion_matrix(y_test, y_pred, labels=["B", "M"])
    mlflow.log_dict(
        {"labels": ["B", "M"], "confusion_matrix": cm.tolist()},
        "confusion_matrix.json",
    )

    # 6. Save the model
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/breast_cancer_adaboost.joblib")
    mlflow.sklearn.log_model(
        model,
        name="best_adaboost_model",
        # safe only because we trained this model ourselves
        skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
    )

    print("Best parameters:", search.best_params_)
    print("Best CV F2:", search.best_score_)
    print("Test metrics:", test_metrics)
    print(cm)
    print("mlflow")
