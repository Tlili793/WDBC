import sys
import time
from pathlib import Path

import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    make_scorer,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

sys.path.append(str(Path(__file__).resolve().parent.parent))
from data.load_data import load_data


POSITIVE_LABEL = "M"   # malignant
NEGATIVE_LABEL = "B"   # benign
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_ITER = 150
CV_FOLDS = 5
REFIT_METRIC = "malignant_f2"


# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

X, y = load_data()
y = np.asarray(y).ravel()

labels, counts = np.unique(y, return_counts=True)
print("Class distribution:", dict(zip(labels.tolist(), counts.tolist())))

if set(labels.tolist()) != {NEGATIVE_LABEL, POSITIVE_LABEL}:
    raise ValueError(f"Expected labels 'B' and 'M', got {labels.tolist()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE,
)


# --------------------------------------------------
# 2. Define pipeline
# --------------------------------------------------

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", MLPClassifier(
        max_iter=3000,
        random_state=RANDOM_STATE,
        tol=1e-4,
    )),
])


# --------------------------------------------------
# 3. Define search space
# --------------------------------------------------

architectures = [
    (8,), (16,), (32,), (64,),
    (16, 8), (32, 16), (64, 32), (128, 64),
    (32, 16, 8), (64, 32, 16), (128, 64, 32),
    (64, 32, 16, 8), (128, 64, 32, 16),
]

param_distributions = [
    {
        "model__hidden_layer_sizes": architectures,
        "model__activation": ["relu", "logistic", "tanh"],
        "model__solver": ["adam", "sgd"],
        "model__learning_rate_init": [0.0001, 0.001, 0.01, 0.1],
        "model__alpha": [0.0001, 0.001, 0.01],
    },
    {
        "model__hidden_layer_sizes": architectures,
        "model__activation": ["relu", "logistic", "tanh"],
        "model__solver": ["lbfgs"],
        "model__alpha": [0.0001, 0.001, 0.01],
    },
]


# --------------------------------------------------
# 4. Cross-validation and scoring
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

scoring = {
    "malignant_recall": make_scorer(
        recall_score, pos_label=POSITIVE_LABEL
    ),
    "malignant_precision": make_scorer(
        precision_score, pos_label=POSITIVE_LABEL, zero_division=0
    ),
    "malignant_f1": make_scorer(
        f1_score, pos_label=POSITIVE_LABEL
    ),
    "malignant_f2": make_scorer(
        fbeta_score, beta=2, pos_label=POSITIVE_LABEL
    ),
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
}

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=N_ITER,
    scoring=scoring,
    refit=REFIT_METRIC,
    cv=cv,
    n_jobs=-1,
    random_state=RANDOM_STATE,
    verbose=1,
    return_train_score=True,
)


# --------------------------------------------------
# 5. MLflow experiment
# --------------------------------------------------

mlflow.set_tracking_uri("sqlite:///mlruns.db")
mlflow.set_experiment("WDBC_ANN_Optimization")

with mlflow.start_run(run_name="ANN_Random_Search"):

    mlflow.log_params({
        "search_method": "RandomizedSearchCV",
        "n_iter": N_ITER,
        "cv_folds": CV_FOLDS,
        "refit_metric": REFIT_METRIC,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    })

    start = time.time()
    search.fit(X_train, y_train)
    mlflow.log_metric("search_duration", time.time() - start)

    # --------------------------------------------------
    # 6. Log every candidate configuration
    # --------------------------------------------------

    results = search.cv_results_

    for i, params in enumerate(results["params"]):
        with mlflow.start_run(
            run_name=f"ANN_Candidate_{i + 1:03}",
            nested=True,
        ):
            mlflow.log_params({
                key.replace("model__", ""): str(value)
                for key, value in params.items()
            })
            mlflow.log_param(
                "candidate_rank",
                int(results[f"rank_test_{REFIT_METRIC}"][i]),
            )

            for metric in scoring:
                mlflow.log_metrics({
                    f"cv_mean_{metric}": float(results[f"mean_test_{metric}"][i]),
                    f"cv_std_{metric}": float(results[f"std_test_{metric}"][i]),
                })

    # --------------------------------------------------
    # 7. Best configuration
    # --------------------------------------------------

    best_model = search.best_estimator_

    mlflow.log_params({
        f"best_{key.replace('model__', '')}": str(value)
        for key, value in search.best_params_.items()
    })
    mlflow.log_metric(f"best_cv_{REFIT_METRIC}", float(search.best_score_))

    # --------------------------------------------------
    # 8. Final test evaluation
    # --------------------------------------------------

    y_pred = best_model.predict(X_test)

    positive_index = list(best_model.classes_).index(POSITIVE_LABEL)
    y_prob = best_model.predict_proba(X_test)[:, positive_index]

    test_metrics = {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_malignant_recall": recall_score(
            y_test, y_pred, pos_label=POSITIVE_LABEL
        ),
        "test_precision": precision_score(
            y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0
        ),
        "test_f1": f1_score(y_test, y_pred, pos_label=POSITIVE_LABEL),
        "test_f2": fbeta_score(
            y_test, y_pred, beta=2, pos_label=POSITIVE_LABEL
        ),
        "test_roc_auc": roc_auc_score(y_test == POSITIVE_LABEL, y_prob),
    }
    mlflow.log_metrics(test_metrics)

    # --------------------------------------------------
    # 9. Save artifacts and model
    # --------------------------------------------------

    mlflow.log_dict(
        classification_report(y_test, y_pred, output_dict=True),
        "classification_report.json",
    )

    class_order = [NEGATIVE_LABEL, POSITIVE_LABEL]
    mlflow.log_dict(
        {
            "labels": class_order,
            "confusion_matrix": confusion_matrix(
                y_test, y_pred, labels=class_order
            ).tolist(),
        },
        "confusion_matrix.json",
    )

    mlflow.sklearn.log_model(
        best_model,
        name="best_ann_model",
        skops_trusted_types=[
            "sklearn.neural_network._stochastic_optimizers.SGDOptimizer",
            "sklearn.neural_network._stochastic_optimizers.AdamOptimizer",
        ],
    )

    print("Best configuration:", search.best_params_)
    print("Best CV F2:", search.best_score_)
    print("Test metrics:", test_metrics)
