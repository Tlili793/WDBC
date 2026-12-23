from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load data (1 = malignant)
data = load_breast_cancer(as_frame=True)
X = data.data
y = (data.target == 0).astype(int)

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 3. Pipeline. K-means is unsupervised: it never sees the labels.
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", KMeans(n_clusters=2, n_init=20, random_state=42)),
])
pipeline.fit(X_train)

# 4. Name each cluster by the majority class of its training samples
train_clusters = pipeline.predict(X_train)
cluster_to_label = np.array(
    [int(y_train[train_clusters == c].mean() > 0.5) for c in range(2)]
)

# Save right after training (the mapping is needed to interpret clusters)
Path("models").mkdir(exist_ok=True)
joblib.dump(
    {"pipeline": pipeline, "cluster_to_label": cluster_to_label},
    "models/breast_cancer_kmeans.joblib",
)
print("Model saved to models/breast_cancer_kmeans.joblib")

# 5. Evaluate
saved = joblib.load("models/breast_cancer_kmeans.joblib")
test_clusters = saved["pipeline"].predict(X_test)
y_pred = saved["cluster_to_label"][test_clusters]

print(f"Adjusted Rand index: {adjusted_rand_score(y_test, test_clusters):.4f}")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=["benign", "malignant"]))
