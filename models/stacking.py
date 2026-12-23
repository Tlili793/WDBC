"""Stacking: logistic regression combines the predictions of the saved models."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

MODEL_DIR = Path(__file__).resolve().parent
# K-means (unsupervised) and ann_paper (not a scikit-learn estimator) are left out
NAMES = ["logreg", "svm", "xgboost", "adaboost", "ann"]

data = load_breast_cancer(as_frame=True)
X, y = data.data, (data.target == 0).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# clone() keeps the tuned settings but drops the fitted weights, to avoid leakage
base = [(n, clone(joblib.load(MODEL_DIR / f"breast_cancer_{n}.joblib"))) for n in NAMES]
stack = StackingClassifier(
    estimators=base,
    final_estimator=LogisticRegression(),
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    stack_method="predict_proba",
)

# Compare every model on the same 10 folds of the training set
folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)
for name, model in base + [("stacking", stack)]:
    s = cross_validate(model, X_train, y_train, cv=folds,
                       scoring=["accuracy", "recall", "roc_auc"])
    print(f"{name:<10} acc {s['test_accuracy'].mean():.2%}  "
          f"recall {s['test_recall'].mean():.2%}  auc {s['test_roc_auc'].mean():.4f}")

# Final fit, save, and test
stack.fit(X_train, y_train)
joblib.dump(stack, MODEL_DIR / "breast_cancer_stacking.joblib")
pred = stack.predict(X_test)
print(f"\nTest: acc {accuracy_score(y_test, pred):.2%}  recall {recall_score(y_test, pred):.2%}  "
      f"auc {roc_auc_score(y_test, stack.predict_proba(X_test)[:, 1]):.4f}")
print(confusion_matrix(y_test, pred))
print("Meta-model weights:", dict(zip(NAMES, np.round(stack.final_estimator_.coef_[0], 2))))
