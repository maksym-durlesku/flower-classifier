"""Tests for classifying a single photo."""

import cv2
import numpy as np

from flower_classifier.flower_predict import predict_image


class FakeModel:
    """Model stub that always prefers the second class."""

    def predict(self, batch, verbose):
        """Check the input shape and return fixed probabilities."""
        assert batch.shape == (1, 180, 180, 3)
        return np.array([[0.1, 0.9]])


def test_predict_returns_most_likely_class(config):
    """The class with the highest probability is returned."""
    photo = np.zeros((50, 70, 3), dtype=np.uint8)
    data = cv2.imencode(".jpg", photo)[1].tobytes()

    result = predict_image(FakeModel(), data, ["daisy", "roses"], config)

    assert result == ("roses", 0.9)
