"""Explain the saved models and log the charts to Final_Evaluation_v2."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import fbeta_score, make_scorer

from common import MODEL_DIR, load_split, start_experiment

try:
    import shap
except ImportError:
    shap = None
    print("shap is not installed, skipping SHAP charts (pip install shap)")

X_train, X_test, y_train, y_test = load_split()
features = list(X_train.columns)

models = {}
for path in sorted(MODEL_DIR.glob("breast_cancer_*.joblib")):
    name = path.stem.replace("breast_cancer_", "")
    if name != "kmeans":
        print("Fitting", name)
        models[name] = clone(joblib.load(path)).fit(X_train, y_train)


def log(fig, name):
    mlflow.log_figure(fig, f"xai/{name}.png", save_kwargs={"bbox_inches": "tight"})
    plt.close("all")


start_experiment("Final_Evaluation_v3")
with mlflow.start_run(run_name="XAI"):
    importance = {}
    for name, model in models.items():
        print("Explaining", name)

        # 1. Permutation importance: drop in F2 when a feature is shuffled
        result = permutation_importance(
            model, X_test, y_test, scoring=make_scorer(fbeta_score, beta=2),
            n_repeats=10, random_state=42,
        )
        importance[name] = pd.Series(result.importances_mean, index=features)
        top = importance[name].nlargest(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(top.index, top,
                xerr=pd.Series(result.importances_std, index=features)[top.index])
        ax.set_title(f"{name}: permutation importance (drop in F2)")
        log(fig, f"{name}/permutation_importance")

        # 2. SHAP: how each feature moves the malignant probability
        if shap is not None:
            explainer = shap.PermutationExplainer(
                lambda data: model.predict_proba(
                    pd.DataFrame(data, columns=features))[:, 1],
                shap.maskers.Independent(X_train, max_samples=50),
                seed=42,
            )
            values = explainer(X_test)
            shap.plots.beeswarm(values, max_display=10, show=False)
            plt.title(f"{name}: SHAP summary")
            log(plt.gcf(), f"{name}/shap_summary")

            # One patient: the first missed cancer, or else the first malignant
            pred = model.predict(X_test)
            missed = np.flatnonzero((y_test == 1) & (pred == 0))
            i = missed[0] if len(missed) else np.flatnonzero(y_test == 1)[0]
            shap.plots.waterfall(values[i], max_display=10, show=False)
            status = "missed cancer" if len(missed) else "detected cancer"
            plt.title(f"{name}: test patient {i} ({status})")
            log(plt.gcf(), f"{name}/shap_patient")

    # 3. Compare the models
    table = pd.DataFrame(importance)
    table = table.loc[table.mean(axis=1).nlargest(12).index]
    fig, ax = plt.subplots(figsize=(9, 6))
    image = ax.imshow(table, cmap="Blues", aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=30)
    ax.set_yticks(range(len(table)), table.index)
    ax.set_title("Permutation importance across models")
    fig.colorbar(image)
    log(fig, "importance_all_models")

    # 4. Partial dependence of the top 3 features
    best = "stacking" if "stacking" in models else next(iter(models))
    fig, ax = plt.subplots(figsize=(12, 4))
    PartialDependenceDisplay.from_estimator(
        models[best], X_test.astype(float), list(table.index[:3]),
        response_method="predict_proba", ax=ax,
    )
    fig.suptitle(f"{best}: partial dependence")
    log(fig, "partial_dependence")

    pd.DataFrame(importance).to_csv(MODEL_DIR.parent / "feature_importance.csv")
    mlflow.log_artifact(str(MODEL_DIR.parent / "feature_importance.csv"), "xai")

print("Done: run 'XAI' > Artifacts > xai")
