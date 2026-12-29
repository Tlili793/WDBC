"""Train the chosen ANN candidates, each in its own MLflow experiment."""
import mlflow
import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import CV, SCORING, load_split, log_test, save_model, start_experiment

CANDIDATES = {
    "139": {
        "solver": "adam", "learning_rate_init": 0.0001,
        "hidden_layer_sizes": (64, 32, 16, 8), "alpha": 0.001,
        "activation": "relu",
    },
    "096": {
        "solver": "adam", "learning_rate_init": 0.001,
        "hidden_layer_sizes": (16,), "alpha": 0.01,
        "activation": "relu",
    },
}

X_train, X_test, y_train, y_test = load_split()

for number, params in CANDIDATES.items():
    print(f"\n=== Candidate {number} ===")
    start_experiment(f"ANN_{number}")

    with mlflow.start_run(run_name=f"ANN_Candidate_{number}"):
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPClassifier(max_iter=3000, tol=1e-4,
                                    random_state=42, **params)),
        ])
        mlflow.log_params({k: str(v) for k, v in params.items()})

        s = cross_validate(model, X_train, y_train, cv=CV, scoring=SCORING, n_jobs=-1)
        for m in SCORING:
            mlflow.log_metrics({
                f"best_cv_{m}": float(np.mean(s[f"test_{m}"])),
                f"cv_std_{m}": float(np.std(s[f"test_{m}"])),
            })
        print(f"CV F2: {s['test_malignant_f2'].mean():.4f} "
              f"(std {s['test_malignant_f2'].std():.4f})")

        model.fit(X_train, y_train)
        log_test(y_test, model.predict(X_test), model.predict_proba(X_test)[:, 1])
        save_model(model, f"ann_{number}")
