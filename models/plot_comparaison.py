"""Draw model comparison charts and log them to Final_Evaluation_v2."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

from common import MODEL_DIR, load_split, start_experiment

start_experiment("WDBC_Final_Evaluation_Optimization")

# Metrics: newest finished run of each model in this experiment
runs = mlflow.search_runs(
    filter_string="attributes.status = 'FINISHED'",
    order_by=["attributes.start_time DESC"],
)
if "metrics.cv_mean_malignant_f2" not in runs:
    raise SystemExit("No model results here. Run stacking_f.py first.")
runs = runs[runs["metrics.cv_mean_malignant_f2"].notna()]
runs = runs.drop_duplicates("tags.mlflow.runName").set_index("tags.mlflow.runName")
runs = runs.sort_values("metrics.cv_mean_malignant_f2", ascending=False)


def metrics(columns):
    table = runs[[f"metrics.{c}" for c in columns]]
    table.columns = list(columns.values())
    return table


def log(fig, name):
    fig.tight_layout()
    mlflow.log_figure(fig, f"charts/{name}.png")
    plt.close(fig)


with mlflow.start_run(run_name="Comparison_Charts"):
    # 1. CV F2 with fold-to-fold spread
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(runs.index, runs["metrics.cv_mean_malignant_f2"],
            xerr=runs["metrics.cv_std_malignant_f2"], capsize=4)
    ax.invert_yaxis()
    ax.set(xlim=(0.9, 1.0), title="CV F2, mean ± std (axis starts at 0.9)")
    log(fig, "cv_f2")

    # 2. Heatmap of all main metrics
    heat = metrics({
        "cv_mean_malignant_f2": "CV F2", "test_malignant_recall": "Test recall",
        "test_precision": "Test precision", "test_f2": "Test F2",
        "test_roc_auc": "Test AUC",
    })
    fig, ax = plt.subplots(figsize=(9, 5))
    image = ax.imshow(heat, cmap="YlGn", vmin=0.9, vmax=1.0, aspect="auto")
    ax.set_xticks(range(heat.shape[1]), heat.columns)
    ax.set_yticks(range(len(heat)), heat.index)
    for i in range(len(heat)):
        for j in range(heat.shape[1]):
            value = heat.iat[i, j]
            ax.text(j, i, f"{value:.3f}", ha="center", va="center",
                    color="white" if value > 0.97 else "black")
    fig.colorbar(image)
    ax.set_title("Metrics by model")
    log(fig, "metrics_heatmap")

    # 3. ROC and precision-recall curves (models are refitted on the training set)
    X_train, X_test, y_train, y_test = load_split()
    scores = {}
    for path in sorted(MODEL_DIR.glob("breast_cancer_*.joblib")):
        name = path.stem.replace("breast_cancer_", "")
        if name != "kmeans":
            model = clone(joblib.load(path)).fit(X_train, y_train)
            scores[name] = (model.predict(X_test), model.predict_proba(X_test)[:, 1])

    for display, filename, title in [
        (RocCurveDisplay, "roc_curves", "ROC curves (test set)"),
        (PrecisionRecallDisplay, "precision_recall", "Precision-recall (test set)"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 6))
        for name, (_, prob) in scores.items():
            display.from_predictions(y_test, prob, name=name, ax=ax)
        ax.set_title(title)
        log(fig, filename)

    # 4. Errors in patients: easier to read than percentages
    errors = pd.DataFrame({
        name: {"Missed cancers": int(((y_test == 1) & (pred == 0)).sum()),
               "False alarms": int(((y_test == 0) & (pred == 1)).sum())}
        for name, (pred, _) in scores.items()
    }).T
    fig, ax = plt.subplots(figsize=(9, 5))
    errors.plot.bar(ax=ax, rot=30)
    for bars in ax.containers:
        ax.bar_label(bars)
    ax.set_title(f"Errors on {len(y_test)} test patients")
    log(fig, "errors")

print("Charts logged to run 'Comparison_Charts' > Artifacts > charts")
