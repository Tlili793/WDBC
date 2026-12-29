import mlflow
import numpy as np
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import get_scorer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import CV, SCORING, load_split, log_test, save_model, start_experiment


def fit(X, y):
    """Cluster without labels, then name each cluster by its majority class."""
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", KMeans(n_clusters=2, n_init=20, random_state=42)),
    ]).fit(X)
    clusters = pipeline.predict(X)
    mapping = np.array([int(y[clusters == c].mean() > 0.5) for c in range(2)])
    return pipeline, mapping


def evaluate(pipeline, mapping, X):
    y_pred = mapping[pipeline.predict(X)]
    dist = pipeline.transform(X)  # distance to each cluster center
    malignant = int(np.argmax(mapping))
    return y_pred, dist[:, 1 - malignant] - dist[:, malignant]


X_train, X_test, y_train, y_test = load_split()
start_experiment("KMeans")

with mlflow.start_run(run_name="KMeans"):
    scores = {m: [] for m in SCORING}
    for tr, va in CV.split(X_train, y_train):
        pipeline, mapping = fit(X_train.iloc[tr], y_train[tr])
        y_pred, y_score = evaluate(pipeline, mapping, X_train.iloc[va])
        for m, spec in SCORING.items():
            func = get_scorer(spec) if isinstance(spec, str) else spec
            value = y_score if m == "roc_auc" else y_pred
            kwargs = getattr(func, "_kwargs", {})
            scores[m].append(func._score_func(y_train[va], value, **kwargs))
    mlflow.log_metrics({f"best_cv_{m}": float(np.mean(v)) for m, v in scores.items()})
    print(f"CV F2: {np.mean(scores['malignant_f2']):.4f}")

    pipeline, mapping = fit(X_train, y_train)
    log_test(y_test, *evaluate(pipeline, mapping, X_test))
    mlflow.log_dict({"cluster_to_label": mapping.tolist()}, "cluster_to_label.json")
    save_model(pipeline, "kmeans",
               obj={"pipeline": pipeline, "cluster_to_label": mapping})
