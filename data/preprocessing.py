
import os
import pandas as pd


def preprocess_and_save(
    X,
    y,
    output_dir="WDBC_preprocessed",
    n_clusters=2,
    random_state=42
):
    """
    Save three feature versions as separate CSV files.

    V1: StandardScaler
    V2: StandardScaler + K-Means cluster
    V3: StandardScaler + K-Means cluster + LR probability

    Note:
    Scalers, K-Means and Logistic Regression must ultimately
    be fitted inside each CV training fold.
    """

    os.makedirs(output_dir, exist_ok=True)

    X = X.copy()
    y = y.squeeze().copy()

    # Combine original features and target
    dataset = X.copy()
    dataset["diagnosis"] = y

    # Save original dataset
    original_path = os.path.join(output_dir, "original.csv")
    dataset.to_csv(original_path, index=False)

    print("Original dataset saved:", original_path)
    print("Observations:", len(dataset))
    print("Features:", X.shape[1])

    return original_path
