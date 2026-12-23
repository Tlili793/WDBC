"""ANN following Rahman et al. (2021), PeerJ Comput. Sci. 7:e344.
Settings marked ASSUMED are not stated in the article."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, train_test_split


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def forward(X, params):
    W1, b1, W2, b2 = params
    h = sigmoid(X @ W1 + b1)
    return h, softmax(h @ W2 + b2)


def cross_entropy(p, y):
    return -np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))


def scale(X, model):
    # Min-max to [-1, 1] (ASSUMED: MATLAB patternnet default)
    return 2 * (X - model["min"]) / (model["max"] - model["min"]) - 1


def predict(model, X):
    _, p = forward(scale(np.asarray(X), model), model["params"])
    return p.argmax(axis=1)


def train_ann(X, y, seed, hidden=15, lr=0.5, max_epochs=10000, patience=6, split=None):
    """lr and max_epochs are ASSUMED; patience=6 is MATLAB's default."""
    X, y = np.asarray(X), np.asarray(y)
    # 70% train, 15% validation, 15% test
    if split is None:
        X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, train_size=0.70, random_state=seed)
        X_val, X_te, y_val, y_te = train_test_split(X_rest, y_rest, test_size=0.5, random_state=seed)
    else:
        # CV fold: hold out part of the training folds for early stopping
        tr, te = split
        X_tr, X_val, y_tr, y_val = train_test_split(
            X[tr], y[tr], test_size=0.15, stratify=y[tr], random_state=seed)
        X_te, y_te = X[te], y[te]

    model = {"min": X_tr.min(axis=0), "max": X_tr.max(axis=0)}
    Z_tr, Z_val = scale(X_tr, model), scale(X_val, model)

    rng = np.random.default_rng(seed)
    params = [rng.uniform(-0.5, 0.5, (X.shape[1], hidden)), np.zeros(hidden),
              rng.uniform(-0.5, 0.5, (hidden, 2)), np.zeros(2)]
    targets = np.eye(2)[y_tr]
    best_loss, best_params, fails = np.inf, None, 0

    for _ in range(max_epochs):
        h, p = forward(Z_tr, params)
        d2 = (p - targets) / len(y_tr)
        d1 = (d2 @ params[2].T) * h * (1 - h)
        grads = [Z_tr.T @ d1, d1.sum(axis=0), h.T @ d2, d2.sum(axis=0)]
        params = [w - lr * g for w, g in zip(params, grads)]  # gradient descent

        val_loss = cross_entropy(forward(Z_val, params)[1], y_val)
        if val_loss < best_loss:
            best_loss, best_params, fails = val_loss, [w.copy() for w in params], 0
        else:
            fails += 1
            if fails >= patience:
                break

    model["params"] = best_params
    acc = {name: (predict(model, a) == b).mean()
           for name, a, b in [("train", X_tr, y_tr), ("val", X_val, y_val), ("test", X_te, y_te)]}
    pred = predict(model, X_te)
    acc["sensitivity"] = (pred[y_te == 1] == 1).mean()
    acc["specificity"] = (pred[y_te == 0] == 0).mean()
    return model, acc


if __name__ == "__main__":
    data = load_breast_cancer()
    y = (data.target == 0).astype(int)  # 1 = malignant
    runs = [train_ann(data.data, y, seed) for seed in range(30)]

    Path("models").mkdir(exist_ok=True)
    joblib.dump(runs[0][0], "models/ann_paper.joblib")  # first run, not the best one

    for key in runs[0][1]:
        values = np.array([r[1][key] for r in runs])
        print(f"{key:<12} mean {values.mean():.2%}   std {values.std():.2%}")

    # 10-fold cross-validation
    folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    scores = []
    for i, split in enumerate(folds.split(data.data, y)):
        acc = train_ann(data.data, y, seed=i, split=split)[1]["test"]
        scores.append(acc)
        print(f"fold {i + 1:>2}: {acc:.2%}")
    print(f"10-fold CV mean {np.mean(scores):.2%}   std {np.std(scores):.2%}")
