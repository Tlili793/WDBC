from ucimlrepo import fetch_ucirepo
import pandas as pd

def load_data():
    # Fetch WDBC dataset
    dataset = fetch_ucirepo(id=17)

    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    # Target column
    y = y.iloc[:, 0]

    print("Dataset loaded successfully!")
    print("Features shape:", X.shape)
    print("Target shape:", y.shape)
    print("\nClasses:")
    print(y.value_counts())

    return X, y