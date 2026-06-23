"""
main.py  —  Iris Classifier API
--------------------------------
FastAPI wrapper around the pre-trained Logistic Regression model.

Endpoints
---------
GET  /          → serves the HTML form (static/index.html)
POST /predict   → accepts JSON measurements, returns predicted species
GET  /health    → basic health-check

Run locally:
    uvicorn main:app --reload --port 8000

Then open http://localhost:8000 in your browser.
"""

from __future__ import annotations

import joblib
import numpy as np
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


# ── Shared state (model + scaler loaded once at startup) ─────────────────────
_state: dict = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artefacts before the app starts serving requests."""
    model_path  = Path("model/iris_model.pkl")
    scaler_path = Path("model/scaler.pkl")

    if not model_path.exists() or not scaler_path.exists():
        raise RuntimeError(
            "Model files not found. Run `python train_model.py` first."
        )

    _state["model"]  = joblib.load(model_path)
    _state["scaler"] = joblib.load(scaler_path)
    _state["labels"] = ["setosa", "versicolor", "virginica"]
    print("✅  Model and scaler loaded successfully.")
    yield
    _state.clear()


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Iris Flower Classifier",
    description="Predict Iris species from sepal & petal measurements.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response schemas ────────────────────────────────────────────────
class MeasurementInput(BaseModel):
    sepal_length: float = Field(..., gt=0, description="Sepal length in cm", example=5.1)
    sepal_width:  float = Field(..., gt=0, description="Sepal width in cm",  example=3.5)
    petal_length: float = Field(..., gt=0, description="Petal length in cm", example=1.4)
    petal_width:  float = Field(..., gt=0, description="Petal width in cm",  example=0.2)


class PredictionOutput(BaseModel):
    predicted_species: str
    confidence:        float          # probability of the top class (0–1)
    all_probabilities: dict[str, float]


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_form():
    """Serve the HTML prediction form."""
    html_path = Path("static/index.html")
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found in static/")
    return HTMLResponse(content=html_path.read_text())


@app.post("/predict", response_model=PredictionOutput)
async def predict(data: MeasurementInput):
    """
    Predict the Iris species for a given set of flower measurements.

    - **sepal_length** : length of the sepal in cm
    - **sepal_width**  : width of the sepal in cm
    - **petal_length** : length of the petal in cm
    - **petal_width**  : width of the petal in cm
    """
    model  = _state.get("model")
    scaler = _state.get("scaler")
    labels = _state.get("labels")

    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    # Build feature array → scale → predict
    features = np.array([[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width,
    ]])

    scaled      = scaler.transform(features)
    prediction  = model.predict(scaled)[0]
    proba       = model.predict_proba(scaled)[0]

    return PredictionOutput(
        predicted_species = labels[prediction],
        confidence        = round(float(proba[prediction]), 4),
        all_probabilities = {
            label: round(float(p), 4)
            for label, p in zip(labels, proba)
        },
    )


@app.get("/health")
async def health():
    """Simple health-check endpoint."""
    return JSONResponse({"status": "ok", "model_loaded": "model" in _state})
