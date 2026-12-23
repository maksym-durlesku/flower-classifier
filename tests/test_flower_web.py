"""Tests for the web app, with a stub instead of the real model."""

import json
import logging

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from flower_classifier import flower_registry, flower_web


METADATA = {
    "version": "v9.9",
    "class_names": ["daisy", "roses"],
    "image_height": 40,
    "image_width": 60,
}


class FakeModel:
    """Model stub that is 80% sure that every photo shows roses."""

    def predict(self, batch, verbose):
        """Check the input shape and return fixed probabilities."""
        assert batch.shape == (1, 40, 60, 3)
        return np.array([[0.2, 0.8]])


@pytest.fixture
def client(config, monkeypatch):
    """Start the application with a stub model and a limit of 1 MB."""
    config.web.max_upload_mb = 1
    monkeypatch.setattr(flower_web, "load_config", lambda: config)
    monkeypatch.setattr(
        flower_registry, "get_model", lambda config: (FakeModel(), METADATA)
    )
    with TestClient(flower_web.app) as test_client:
        yield test_client


def upload(client, data):
    """Send a file to the application."""
    return client.post("/predict", files={"file": ("secret.jpg", data)})


def encode_photo(extension):
    """Create the content of a small image file."""
    photo = np.zeros((50, 70, 3), dtype=np.uint8)
    return cv2.imencode(extension, photo)[1].tobytes()


def test_page_shows_the_flowers_and_model_version(client):
    """The upload page follows the model that is loaded."""
    response = client.get("/")

    assert response.status_code == 200
    assert 'type="file"' in response.text
    assert "daisy or roses" in response.text
    assert "v9.9" in response.text


@pytest.mark.parametrize("path", ["style.css", "app.js"])
def test_page_files_are_served(client, path):
    """The style and script of the page are available."""
    assert client.get(f"/static/{path}").status_code == 200


@pytest.mark.parametrize("extension", [".jpg", ".png", ".webp"])
def test_uploaded_photo_is_classified(client, extension):
    """Every supported image type gives a prediction."""
    response = upload(client, encode_photo(extension))

    assert response.status_code == 200
    assert response.json() == {
        "flower": "roses",
        "probability": 0.8,
        "probabilities": {"daisy": 0.2, "roses": 0.8},
        "model_version": "v9.9",
    }


@pytest.mark.parametrize("data, status, message", [
    (b"not an image", 400, "not a readable photo"),
    (b"", 400, "not a readable photo"),
    (b"0" * (1024 * 1024 + 1), 413, "larger than 1 MB"),
])
def test_wrong_files_get_a_clear_error(client, data, status, message):
    """The visitor is told what is wrong with the file."""
    response = upload(client, data)

    assert response.status_code == status
    assert message in response.json()["detail"]


def test_request_without_a_file_is_refused(client):
    """FastAPI checks that a file is sent."""
    assert client.post("/predict").status_code == 422


def test_health_reports_the_model_version(client):
    """The cloud can check whether the application works."""
    assert client.get("/health").json() == {
        "status": "ok", "model_version": "v9.9",
    }


def test_metrics_count_predictions_and_refused_files(client):
    """Predictions are counted per flower, for monitoring."""
    def read(line):
        """Return the value of one metric."""
        rows = client.get("/metrics").text.splitlines()
        return sum(float(r.split()[-1]) for r in rows if r.startswith(line))

    predicted = 'flower_predictions_total{flower="roses"'
    refused = 'flower_rejected_uploads_total{reason="not_an_image"}'
    before = read(predicted), read(refused)

    upload(client, encode_photo(".jpg"))
    upload(client, b"not an image")

    assert (read(predicted), read(refused)) == (before[0] + 1, before[1] + 1)


def test_prediction_is_logged_without_the_file_name(client, caplog):
    """The log has the result as JSON, but nothing about the visitor."""
    with caplog.at_level(logging.INFO, logger=flower_web.logger.name):
        upload(client, encode_photo(".jpg"))

    record = json.loads(caplog.records[-1].message)
    assert record["flower"] == "roses"
    assert record["probability"] == 0.8
    assert "secret" not in caplog.text


def test_app_does_not_start_without_a_model(config, monkeypatch):
    """A broken version stops at once instead of failing for visitors."""
    def fail(config):
        """Act as if the model can not be found."""
        raise FileNotFoundError("No model")

    monkeypatch.setattr(flower_web, "load_config", lambda: config)
    monkeypatch.setattr(flower_registry, "get_model", fail)

    with pytest.raises(FileNotFoundError), TestClient(flower_web.app):
        pass


def test_model_version_can_come_from_the_environment(monkeypatch):
    """Another model can be deployed without changing the code."""
    monkeypatch.setenv("MODEL_VERSION", "v2.0")

    assert flower_web.load_config().registry.version == "v2.0"
