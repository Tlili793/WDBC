import mlflow
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import CV, grid_search, load_split, log_test, save_model, start_experiment

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", SVC()),
])
grid = [
    {"model__kernel": ["linear"], "model__C": [0.01, 0.1, 1, 10]},
    {"model__kernel": ["rbf"], "model__C": [0.1, 1, 10, 100],
     "model__gamma": ["scale", 0.001, 0.01, 0.1]},
]

X_train, X_test, y_train, y_test = load_split()
start_experiment("SVM")

with mlflow.start_run(run_name="SVM_Grid_Search"):
    best = grid_search(pipeline, grid, X_train, y_train)
    # Calibrate so the model can output probabilities
    model = CalibratedClassifierCV(best, cv=CV, ensemble=False).fit(X_train, y_train)
    log_test(y_test, model.predict(X_test), model.predict_proba(X_test)[:, 1])
    save_model(model, "svm")
