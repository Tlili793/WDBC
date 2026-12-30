from contextlib import asynccontextmanager
from threading import Lock

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.registry import DEFAULT_MODEL, available_models, model_path
from api.schemas import PredictRequest, PredictResponse
from api.xai import ModelExplainer

LABELS = {0: "Benign", 1: "Malignant"}
STRING_LABELS = {"B": 0, "M": 1}


def load_model(name):
    try:
        return joblib.load(model_path(name))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def normalize_prediction(raw):
    if isinstance(raw, str) and raw in STRING_LABELS:
        return STRING_LABELS[raw]
    return int(raw)


def get_model(app, name):
    name = name or DEFAULT_MODEL
    with app.state.model_lock:
        if name not in app.state.models:
            model = load_model(name)
            app.state.models[name] = model
            app.state.explainers[name] = ModelExplainer(model)
        return app.state.models[name], app.state.explainers[name]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = {}
    app.state.explainers = {}
    app.state.model_lock = Lock()
    model = load_model(DEFAULT_MODEL)
    app.state.models[DEFAULT_MODEL] = model
    app.state.explainers[DEFAULT_MODEL] = ModelExplainer(model)
    yield


app = FastAPI(title="WDBC Breast Cancer Prediction API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    model_loaded = DEFAULT_MODEL in app.state.models
    return {"status": "ok" if model_loaded else "degraded", "model_loaded": model_loaded}


@app.get("/models")
def list_models():
    return {"default": DEFAULT_MODEL, "models": available_models()}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    model_name = request.model_name or DEFAULT_MODEL
    model, explainer = get_model(app, model_name)

    features = request.features.model_dump()
    try:
        input_df = pd.DataFrame([features], columns=list(model.feature_names_in_))
    except Exception:
        input_df = pd.DataFrame([features])

    try:
        prediction = normalize_prediction(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc

    explanation = None
    if explainer is not None:
        try:
            explanation = explainer.explain(input_df)
        except Exception:
            explanation = None

    return PredictResponse(
        model_name=model_name,
        prediction=prediction,
        label=LABELS.get(prediction, str(prediction)),
        malignant_probability=probability,
        explanation=explanation,
    )
