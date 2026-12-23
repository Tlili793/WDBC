import numpy as np

from scipy.stats import loguniform
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    make_scorer,
    recall_score,
    classification_report,
    roc_auc_score
)
import sys
from pathlib import Path

# Add the parent directory (project_root) to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from data.load_data import load_data
# X and y are your preprocessed features and target.
# Ensure malignant is encoded as 1.
X, y = load_data()
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Pipeline prevents data leakage during cross-validation.
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", MLPClassifier(
        max_iter=3000,
        random_state=42,
        tol=1e-4
    ))
])

architectures = [
    (8,), (16,), (32,), (64,),
    (16, 8), (32, 16), (64, 32), (128, 64),
    (32, 16, 8), (64, 32, 16),
    (128, 64, 32),
    (64, 32, 16, 8),
    (128, 64, 32, 16)
]

# Separate search spaces because LBFGS does not use learning_rate_init.
param_distributions = [
    {
        "model__hidden_layer_sizes": architectures,
        "model__activation": ["relu", "logistic", "tanh"],
        "model__solver": ["adam", "sgd"],
        "model__learning_rate_init": [0.0001, 0.001, 0.01, 0.1],
        "model__alpha": [0.0001, 0.001, 0.01]
    },
    {
        "model__hidden_layer_sizes": architectures,
        "model__activation": ["relu", "logistic", "tanh"],
        "model__solver": ["lbfgs"],
        "model__alpha": [0.0001, 0.001, 0.01]
    }
]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "malignant_recall": make_scorer(
        recall_score,
        pos_label=1
    ),
    "f1": "f1",
    "roc_auc": "roc_auc",
    "accuracy": "accuracy"
}

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=150,
    scoring=scoring,
    refit="malignant_recall",
    cv=cv,
    n_jobs=-1,
    random_state=42,
    verbose=2,
    return_train_score=True
)

search.fit(X_train, y_train)

print("Best configuration:")
print(search.best_params_)

print("Best CV malignant recall:")
print(search.best_score_)

# Evaluate only once on the untouched test set.
best_model = search.best_estimator_
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred))
print("Test ROC-AUC:", roc_auc_score(y_test, y_prob))