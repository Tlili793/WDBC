from pathlib import Path

import numpy as np
import pandas as pd
import shap

BASE_DIR = Path(__file__).resolve().parent.parent
BACKGROUND_PATH = BASE_DIR / "WDBC_preprocessed" / "original.csv"
BACKGROUND_SIZE = 50


class ModelExplainer:
    def __init__(self, model, background_path=BACKGROUND_PATH, background_size=BACKGROUND_SIZE):
        df = pd.read_csv(background_path)
        features = list(model.feature_names_in_)
        background = df[features].astype(float).sample(
            n=min(background_size, len(df)), random_state=42
        )
        self.features = features
        self.explainer = shap.PermutationExplainer(
            lambda data: model.predict_proba(pd.DataFrame(data, columns=features))[:, 1],
            shap.maskers.Independent(background, max_samples=background_size),
            seed=42,
        )

    def explain(self, input_df, top_k=10):
        values = self.explainer(
            input_df[self.features].to_numpy(),
            max_evals=2 * len(self.features) + 1,
            silent=True,
        )
        shap_values = np.asarray(values.values)[0]
        base_value = float(np.asarray(values.base_values)[0])
        row = input_df[self.features].iloc[0]
        contributions = [
            {
                "feature": feature,
                "value": float(row[feature]),
                "shap_value": float(shap_value),
            }
            for feature, shap_value in zip(self.features, shap_values)
        ]
        contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
        return {
            "base_value": base_value,
            "contributions": contributions[:top_k],
        }
