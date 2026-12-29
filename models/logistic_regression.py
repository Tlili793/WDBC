import mlflow
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import grid_search, load_split, log_test, save_model, start_experiment

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=5000)),
])
grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__class_weight": [None, "balanced"],
}

X_train, X_test, y_train, y_test = load_split()
start_experiment("LogReg")

with mlflow.start_run(run_name="LogReg_Grid_Search"):
    model = grid_search(pipeline, grid, X_train, y_train)
    log_test(y_test, model.predict(X_test), model.predict_proba(X_test)[:, 1])
    save_model(model, "logreg")
