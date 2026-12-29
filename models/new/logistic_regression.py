from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load data. Recode so that 1 = malignant (the class we want to detect).
data = load_breast_cancer(as_frame=True)
X = data.data
y = (data.target == 0).astype(int)

# 2. Hold out a test set before fitting anything
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 3. Preprocessing + model. Each step is fitted on training folds only (no leakage).
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),  # no gaps here, but protects new data
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=5000)),
])

# 4. Tune regularization strength and class weighting with cross-validation
param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__class_weight": [None, "balanced"],
}
search = GridSearchCV(
    pipeline,
    param_grid,
    scoring="roc_auc",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1,
)
search.fit(X_train, y_train)

# 5. Evaluate once on the test set
y_pred = search.predict(X_test)
y_prob = search.predict_proba(X_test)[:, 1]

print("Best parameters:", search.best_params_)
print(f"CV ROC AUC:   {search.best_score_:.4f}")
print(f"Test ROC AUC: {roc_auc_score(y_test, y_prob):.4f}")
print("\nConfusion matrix (rows = true, columns = predicted; benign, malignant):")
print(confusion_matrix(y_test, y_pred))
print()
print(classification_report(y_test, y_pred, target_names=["benign", "malignant"]))

# 6. Most influential features (coefficients are on standardized inputs)
coefs = search.best_estimator_.named_steps["model"].coef_[0]
ranked = sorted(zip(X.columns, coefs), key=lambda t: abs(t[1]), reverse=True)
print("Top 10 features (positive = pushes toward malignant):")
for name, value in ranked[:10]:
    print(f"  {name:<25} {value:+.3f}")

search.fit(X_train, y_train)

# Save the trained pipeline
from pathlib import Path
import joblib

Path("models").mkdir(exist_ok=True)
joblib.dump(search.best_estimator_, "models/breast_cancer_logreg.joblib")
print("Model saved to models/breast_cancer_logreg.joblib")

# 5. Evaluate once on the test set
y_pred = search.predict(X_test)