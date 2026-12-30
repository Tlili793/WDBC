# WDBC Breast Cancer Prediction

End-to-end ML app for the Wisconsin Diagnostic Breast Cancer (WDBC) dataset: a FastAPI backend serving trained scikit-learn models with Pydantic validation and per-prediction SHAP explanations, a React/Vite frontend with an interactive guided tour, and MLflow experiment tracking.

## Project structure

```
.
├── api/
│   ├── main.py         # FastAPI app: /health, /models, /predict
│   ├── schemas.py      # Pydantic request/response models
│   ├── registry.py     # Dynamic model discovery from models/breast_cancer_*.joblib
│   └── xai.py          # SHAP PermutationExplainer wrapper
├── front/              # React + Vite frontend (nginx in Docker)
│   ├── src/App.jsx
│   ├── src/App.css
│   ├── nginx.conf
│   └── Dockerfile
├── models/             # Trained .joblib pipelines
├── WDBC_preprocessed/  # original.csv (used as SHAP background data)
├── mlruns.db           # MLflow tracking DB (root)
├── mlruns/             # MLflow artifacts
├── Dockerfile          # Backend + MLflow image (Python 3.14-slim)
├── docker-compose.yml  # backend, frontend, mlflow
└── requirements.txt    # Pinned runtime dependencies
```

## Quick start (Docker Compose)

```bash
docker compose up -d --build
docker compose logs -f
```

| Service  | URL                                        | Notes |
| -------- | ------------------------------------------ | ----- |
| Frontend | http://localhost:8080                      | nginx proxies `/predict`, `/health`, `/models` to `backend:8000` |
| Backend  | http://localhost:8003/docs                 | OpenAPI/Swagger UI |
| MLflow   | http://localhost:5001/#/experiments        | Uses root `./mlruns.db` |

Compose variables (override in `.env` or shell): `BACKEND_PORT` (default `8003`), `FRONTEND_PORT` (default `8080`), `MLFLOW_PORT` (default `5001`), `VITE_MLFLOW_URL` (default `http://127.0.0.1:5001/#/experiments`).

MLflow stores absolute artifact paths (e.g. `/home/moham/projects/ML_Projects/WDBC_ANN/mlruns/1`) in `mlruns.db`, so the `mlflow` service mounts the project root at that exact path to keep artifacts accessible.

Stop everything with `docker compose down` (host DB and artifacts are untouched).

## API

### `GET /health`
```json
{"status": "ok", "model_loaded": true}
```

### `GET /models`
```json
{"default": "ann_139", "models": ["adaboost", "ann_096", "ann_139", "stacking", "svm", "xgboost"]}
```

### `POST /predict`
`model_name` is optional; when omitted, `ann_139` is used. An unknown name returns `400` with the list of valid models. All 30 features are required (`422` on missing/invalid values).

```bash
curl -X POST http://localhost:8003/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "model_name": "ann_139",
    "features": {
      "radius1": 17.99, "texture1": 10.38, "perimeter1": 122.8, "area1": 1001.0,
      "smoothness1": 0.1184, "compactness1": 0.2776, "concavity1": 0.3001,
      "concave_points1": 0.1471, "symmetry1": 0.2419, "fractal_dimension1": 0.07871,
      "radius2": 1.095, "texture2": 0.9053, "perimeter2": 8.589, "area2": 153.4,
      "smoothness2": 0.006399, "compactness2": 0.04904, "concavity2": 0.05373,
      "concave_points2": 0.01587, "symmetry2": 0.03003, "fractal_dimension2": 0.006193,
      "radius3": 25.38, "texture3": 17.33, "perimeter3": 184.6, "area3": 2019.0,
      "smoothness3": 0.1622, "compactness3": 0.6656, "concavity3": 0.7119,
      "concave_points3": 0.2654, "symmetry3": 0.4601, "fractal_dimension3": 0.1189
    }
  }'
```

Response:
```json
{
  "model_name": "ann_139",
  "prediction": 1,
  "label": "Malignant",
  "malignant_probability": 0.9999999764,
  "explanation": {
    "base_value": 0.2838018821,
    "contributions": [
      {"feature": "perimeter2", "value": 8.589, "shap_value": 0.1520639955}
    ]
  }
}
```

`prediction` is normalized to `0 = Benign`, `1 = Malignant` across all models (including `adaboost`, whose raw classes are `B`/`M`). `malignant_probability` is `predict_proba(...)[:, 1]`.

## Explanations (XAI)

`api/xai.py` builds a `shap.PermutationExplainer` around the selected model's malignant probability, using a deterministic 50-row background sample from `WDBC_preprocessed/original.csv`. Each response returns `base_value` (baseline malignant probability) and the top 10 features ranked by `|shap_value|` (probability-point contributions). A SHAP failure degrades to `explanation: null` without failing the prediction.

## Frontend

- 30 numeric inputs grouped into Mean / SE / Worst features, plus "Load malignant sample", "Load benign sample", and "Clear".
- Model dropdown populated from `GET /models` (default `ann_139`).
- Result panel + SHAP contribution bars (red `+` toward Malignant, green `−` toward Benign).
- Interactive 8-step tour with spotlights/arrows on first visit (saved in `localStorage` as `wdbc_tour_seen`), reopenable via the `!` button.
- Header "MLflow" button opens the experiments page in a new tab.

## Local development (without Docker)

Install pinned dependencies in a virtualenv:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Backend (port 8002 is the Vite proxy default):
```bash
uvicorn api.main:app --port 8002 --reload
```

Frontend:
```bash
cd front && npm install && npm run dev
```
See `front/.env.example`: `VITE_API_URL` (same-origin/proxy when empty), `VITE_API_TARGET` (Vite dev proxy target, default `http://localhost:8002`), `VITE_MLFLOW_URL` (MLflow button target).

MLflow UI on the root tracking DB:
```bash
mlflow ui --backend-store-uri sqlite:///mlruns.db --host 127.0.0.1 --port 5000
```

## Notes on ports

Host ports 5000 (MLflow), 8000, 8001, 8002, and 5173 may be used by local development processes. Compose defaults avoid them (`8003`, `8080`, `5001`). To use `MLFLOW_PORT=5000`, stop any process already listening on 5000 first.
