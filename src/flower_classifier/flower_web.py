"""Web app that predicts the type of flower in an uploaded photo."""

import json
import logging
import pathlib
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel

from flower_classifier import flower_registry
from flower_classifier.flower_predict import predict_probabilities


PACKAGE_DIR = pathlib.Path(__file__).resolve().parent
CONFIG_DIR = PACKAGE_DIR.parents[1] / "conf"

PREDICTIONS = Counter(
    "flower_predictions", "Classified photos", ["flower", "model_version"]
)
REJECTED = Counter("flower_rejected_uploads", "Refused uploads", ["reason"])
DURATION = Histogram("flower_prediction_seconds", "Time to classify a photo")
PROBABILITY = Histogram(
    "flower_probability", "Probability of the predicted flower",
    buckets=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1],
)

logger = logging.getLogger(__name__)
templates = Jinja2Templates(PACKAGE_DIR / "templates")


class Prediction(BaseModel):
    """The answer for one photo."""

    flower: str
    probability: float
    probabilities: dict[str, float]
    model_version: str


class Health(BaseModel):
    """The state of the application."""

    status: str
    model_version: str


def load_config() -> DictConfig:
    """Load the project configuration without starting a Hydra job.

    Returns:
        The configuration from `conf/config.yaml`.
    """
    with initialize_config_dir(str(CONFIG_DIR), version_base="1.3"):
        return compose("config")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once, before the first visitor arrives.

    Without a working model the application does not start. A broken version
    can therefore never replace a working one in the cloud.

    Args:
        app: The application.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config()
    model, metadata = flower_registry.get_model(config)
    # The first prediction is slow, so do it now with an empty photo.
    size = metadata["image_height"], metadata["image_width"]
    model.predict(np.zeros((1, *size, 3), dtype=np.float32), verbose=0)

    app.state.model = model
    app.state.metadata = metadata
    app.state.max_upload_mb = config.web.max_upload_mb
    logger.info("Model %s is ready", metadata["version"])
    yield


app = FastAPI(
    title="Flower Classifier",
    description="Predicts the type of flower in a photo.",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=PACKAGE_DIR / "static"), "static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def show_page(request: Request) -> HTMLResponse:
    """Show the page to upload a photo."""
    state = request.app.state
    return templates.TemplateResponse(request, "index.html", {
        "class_names": state.metadata["class_names"],
        "model_version": state.metadata["version"],
        "max_upload_mb": state.max_upload_mb,
    })


@app.post("/predict", responses={
    400: {"description": "The file is not a readable image"},
    413: {"description": "The file is too large"},
})
def predict(request: Request, file: UploadFile) -> Prediction:
    """Predict the type of flower in a JPEG, PNG or WebP photo."""
    state = request.app.state
    limit = state.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        REJECTED.labels("too_large").inc()
        raise HTTPException(
            413, f"The photo is larger than {state.max_upload_mb} MB"
        )

    start = time.perf_counter()
    try:
        probabilities = predict_probabilities(
            state.model,
            data,
            state.metadata["class_names"],
            state.metadata["image_width"],
            state.metadata["image_height"],
        )
    except ValueError as error:
        REJECTED.labels("not_an_image").inc()
        raise HTTPException(
            400, "This is not a readable photo. Use a JPEG, PNG or WebP file"
        ) from error
    seconds = time.perf_counter() - start

    flower = max(probabilities, key=probabilities.get)
    prediction = Prediction(
        flower=flower,
        probability=probabilities[flower],
        probabilities=probabilities,
        model_version=state.metadata["version"],
    )
    PREDICTIONS.labels(flower, prediction.model_version).inc()
    PROBABILITY.observe(prediction.probability)
    DURATION.observe(seconds)
    # The photo and its file name are private, so they are not logged.
    logger.info(json.dumps({
        "event": "prediction",
        "flower": flower,
        "probability": round(prediction.probability, 4),
        "model_version": prediction.model_version,
        "upload_bytes": len(data),
        "milliseconds": round(seconds * 1000),
    }))
    return prediction


@app.get("/health")
def check_health(request: Request) -> Health:
    """Tell that the application runs and which model it uses."""
    return Health(
        status="ok", model_version=request.app.state.metadata["version"]
    )


@app.get("/metrics", response_class=Response)
def show_metrics() -> Response:
    """Return counts and durations in the format of Prometheus."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
