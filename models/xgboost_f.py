import mlflow
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier

from common import grid_search, load_split, log_test, save_model, start_experiment

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1)),
])
grid = {
    "model__n_estimators": [100, 300],
    "model__max_depth": [2, 3, 4],
    "model__learning_rate": [0.03, 0.1, 0.3],
    "model__subsample": [0.8, 1.0],
}

X_train, X_test, y_train, y_test = load_split()
start_experiment("XGBoost")

with mlflow.start_run(run_name="XGBoost_Grid_Search"):
    model = grid_search(pipeline, grid, X_train, y_train)
    log_test(y_test, model.predict(X_test), model.predict_proba(X_test)[:, 1])
    save_model(model, "xgboost")
