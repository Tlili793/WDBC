from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
DEFAULT_MODEL = "ann_139"


def available_models():
    return sorted(
        path.stem.removeprefix("breast_cancer_")
        for path in MODEL_DIR.glob("breast_cancer_*.joblib")
    )


def model_path(name):
    if name not in available_models():
        raise ValueError(f"Unknown model '{name}'. Available models: {available_models()}")
    return MODEL_DIR / f"breast_cancer_{name}.joblib"
