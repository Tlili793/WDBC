"""Evaluate every saved model and their stacking in one MLflow experiment."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import skops.io as sio
from sklearn.base import clone
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay)
from sklearn.model_selection import cross_validate

from common import (CV, MODEL_DIR, ROOT, SCORING, load_split, log_test,
                    save_model, start_experiment)

# Stacking output and K-means (unsupervised) are not base models
SKIP = {"stacking", "kmeans"}

base = []
for path in sorted(MODEL_DIR.glob("breast_cancer_*.joblib")):
    name = path.stem.replace("breast_cancer_", "")
    if name not in SKIP:
        # clone() keeps the tuned settings; each model is refitted on the same split
        base.append((name, clone(joblib.load(path))))
if len(base) < 2:
    raise SystemExit(f"Need at least 2 saved models in {MODEL_DIR}")
print("Base models:", [name for name, _ in base])

X_train, X_test, y_train, y_test = load_split()
stack = StackingClassifier(
    estimators=base,
    final_estimator=LogisticRegression(),
    cv=CV,
    stack_method="predict_proba",
)


predictions = {}  # name -> (predicted labels, malignant probability)


def log_charts(table):
    """Save the comparison charts in the active run, under charts/."""
    def log(fig, name):
        fig.tight_layout()
        mlflow.log_figure(fig, f"charts/{name}.png")
        plt.close(fig)

    t = table.set_index("model")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(t.index, t["cv_mean_malignant_f2"],
            xerr=t["cv_std_malignant_f2"], capsize=4)
    ax.invert_yaxis()
    ax.set(xlim=(0.9, 1.0), title="CV F2 (mean ± std, axis starts at 0.9)")
    log(fig, "cv_f2")

    for prefix, label in [("cv_mean_malignant_", "Cross-validation"), ("test_", "Test")]:
        recall = "cv_mean_malignant_recall" if prefix.startswith("cv") else "test_malignant_recall"
        data = t[[recall, f"{prefix}precision", f"{prefix}f2"]]
        data.columns = ["recall", "precision", "F2"]
        fig, ax = plt.subplots(figsize=(10, 5))
        data.plot.bar(ax=ax, rot=30)
        ax.set(ylim=(0.8, 1.02), xlabel="",
               title=f"{label} metrics (axis starts at 0.8)")
        ax.legend(loc="lower right")
        log(fig, f"{prefix.split('_')[0]}_metrics")

    for display, name in [(RocCurveDisplay, "roc_curves"),
                          (PrecisionRecallDisplay, "precision_recall_curves")]:
        fig, ax = plt.subplots(figsize=(7, 6))
        for model_name, (_, score) in predictions.items():
            display.from_predictions(y_test, score, name=model_name, ax=ax)
        ax.set_title(name.replace("_", " ").title() + " (test set)")
        log(fig, name)

    cols = 3
    rows = -(-len(predictions) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (model_name, (y_pred, _)) in zip(axes.flat, predictions.items()):
        ax.axis("on")
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, display_labels=["B", "M"], ax=ax, colorbar=False)
        ax.set_title(model_name)
    log(fig, "confusion_matrices")


def evaluate(name, model):
    """One nested run: CV on the training set, then the test set."""
    print(f"\n=== {name} ===")
    with mlflow.start_run(run_name=name, nested=True) as run:
        s = cross_validate(model, X_train, y_train, cv=CV, scoring=SCORING)
        for m in SCORING:
            mlflow.log_metrics({
                f"cv_mean_{m}": float(np.mean(s[f"test_{m}"])),
                f"cv_std_{m}": float(np.std(s[f"test_{m}"])),
            })
        model.fit(X_train, y_train)
        y_pred, y_score = model.predict(X_test), model.predict_proba(X_test)[:, 1]
        predictions[name] = (y_pred, y_score)
        log_test(y_test, y_pred, y_score)

        if name == "stacking":
            meta = model.final_estimator_
            weights = dict(zip([n for n, _ in base], meta.coef_[0].round(3).tolist()))
            mlflow.log_params({"meta_model": "LogisticRegression", "meta_C": meta.C})
            mlflow.log_dict(
                {"weights": weights, "intercept": float(meta.intercept_[0])},
                "meta_model.json",
            )
            print("Meta-model weights:", weights)
            save_model(model, "stacking")
        else:
            # Log to MLflow only, so the original .joblib file is not overwritten.
            # Trusting the types is safe because we trained the model ourselves.
            mlflow.sklearn.log_model(
                model, name=f"{name}_model",
                skops_trusted_types=sio.get_untrusted_types(data=sio.dumps(model)),
            )

    return {"model": name, **mlflow.get_run(run.info.run_id).data.metrics}


start_experiment("Final_Evaluation_V3")
with mlflow.start_run(run_name="All_Models"):
    rows = [evaluate(name, model) for name, model in base + [("stacking", stack)]]

    table = pd.DataFrame(rows).sort_values("cv_mean_malignant_f2", ascending=False)
    columns = ["model", "cv_mean_malignant_f2", "cv_std_malignant_f2",
               "test_malignant_recall", "test_precision", "test_f2", "test_roc_auc"]
    table.to_csv(ROOT / "final_evaluation.csv", index=False)
    mlflow.log_artifact(str(ROOT / "final_evaluation.csv"))
    log_charts(table)

    print("\n" + table[columns].round(4).to_string(index=False))
    print("\nMLflow database:", ROOT / "mlruns.db")
