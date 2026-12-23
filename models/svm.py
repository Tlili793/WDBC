from pathlib import Path

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Load data (1 = malignant)
data = load_breast_cancer(as_frame=True)
X = data.data
y = (data.target == 0).astype(int)

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 3. Pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", SVC()),
])

# 4. Tune
param_grid = [
    {"model__kernel": ["linear"], "model__C": [0.01, 0.1, 1, 10]},
    {"model__kernel": ["rbf"], "model__C": [0.1, 1, 10, 100],
     "model__gamma": ["scale", 0.001, 0.01, 0.1]},
]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(pipeline, param_grid, scoring="roc_auc", cv=cv, n_jobs=-1)
search.fit(X_train, y_train)

# Calibrate so the model can output probabilities, then save
final_model = CalibratedClassifierCV(search.best_estimator_, cv=cv, ensemble=False)
final_model.fit(X_train, y_train)

Path("models").mkdir(exist_ok=True)
joblib.dump(final_model, "models/breast_cancer_svm.joblib")
print("Model saved to models/breast_cancer_svm.joblib")

# 5. Evaluate
model = joblib.load("models/breast_cancer_svm.joblib")
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Best parameters:", search.best_params_)
print(f"CV ROC AUC:   {search.best_score_:.4f}")
print(f"Test ROC AUC: {roc_auc_score(y_test, y_prob):.4f}")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=["benign", "malignant"]))