"""FastAPI service for the Iris flower classifier."""
from __future__ import annotations
from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
FRONTEND_FILE = BASE_DIR / "iris_classifier_standalone.html"
_state: dict = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path, scaler_path = MODEL_DIR / "iris_model.pkl", MODEL_DIR / "scaler.pkl"
    if not model_path.is_file() or not scaler_path.is_file():
        raise RuntimeError("Model artifacts are missing. Run 'python train_model.py' first.")
    model, scaler = joblib.load(model_path), joblib.load(scaler_path)
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise RuntimeError("Saved classifier must provide predict_proba() and classes_.")
    _state.update(model=model, scaler=scaler, labels={0:"setosa",1:"versicolor",2:"virginica"})
    yield
    _state.clear()

app = FastAPI(title="Iris Flower Classifier",
              description="Predict Iris species from sepal and petal measurements.",
              version="1.1.0", lifespan=lifespan)

class MeasurementInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sepal_length: float = Field(gt=0, allow_inf_nan=False, description="Sepal length in cm", examples=[5.1])
    sepal_width: float = Field(gt=0, allow_inf_nan=False, description="Sepal width in cm", examples=[3.5])
    petal_length: float = Field(gt=0, allow_inf_nan=False, description="Petal length in cm", examples=[1.4])
    petal_width: float = Field(gt=0, allow_inf_nan=False, description="Petal width in cm", examples=[0.2])

class PredictionOutput(BaseModel):
    predicted_species: str
    confidence: float
    all_probabilities: dict[str, float]

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_form():
    if not FRONTEND_FILE.is_file():
        raise HTTPException(status_code=500, detail="Prediction interface file is missing.")
    return HTMLResponse(FRONTEND_FILE.read_text(encoding="utf-8"))

@app.post("/predict", response_model=PredictionOutput)
async def predict(data: MeasurementInput):
    model, scaler, labels = (_state.get(k) for k in ("model","scaler","labels"))
    if model is None or scaler is None or labels is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    features = np.asarray([[data.sepal_length,data.sepal_width,data.petal_length,data.petal_width]],dtype=float)
    try:
        probabilities = model.predict_proba(scaler.transform(features))[0]
        probability_by_label = {labels[int(class_id)]:round(float(p),4)
                                 for class_id,p in zip(model.classes_,probabilities)}
        species = max(probability_by_label,key=probability_by_label.get)
        return PredictionOutput(predicted_species=species,confidence=probability_by_label[species],
                                all_probabilities=probability_by_label)
    except (ValueError,KeyError,TypeError) as exc:
        raise HTTPException(status_code=500,detail="Unable to generate a prediction.") from exc

@app.get("/health")
async def health():
    return {"status":"ok","model_loaded":_state.get("model") is not None}
