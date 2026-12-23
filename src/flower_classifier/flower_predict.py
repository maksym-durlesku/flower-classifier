"""Classify a flower photo with a trained model."""

import numpy as np
from omegaconf import DictConfig
from tensorflow import keras

from flower_classifier.flower_image import decode_image, resize_image


def predict_probabilities(
    model: keras.Model,
    data: bytes,
    class_names: list[str],
    width: int,
    height: int,
) -> dict[str, float]:
    """Calculate how likely every class is for a single photo.

    Args:
        model: The trained model.
        data: The content of the image file.
        class_names: Class names, in the order of the model outputs.
        width: The image width that the model expects.
        height: The image height that the model expects.

    Returns:
        The probability of each class.

    Raises:
        ValueError: If the content is not a readable image.
    """
    image = resize_image(decode_image(data), width, height)
    probabilities = model.predict(image[np.newaxis], verbose=0)[0]
    return dict(zip(class_names, map(float, probabilities), strict=True))


def predict_image(
    model: keras.Model,
    data: bytes,
    class_names: list[str],
    config: DictConfig,
) -> tuple[str, float]:
    """Classify a single photo.

    Args:
        model: The trained model.
        data: The content of the image file.
        class_names: Class names, in the order of the model outputs.
        config: The project configuration.

    Returns:
        The most likely class and its probability.

    Raises:
        ValueError: If the content is not a readable image.
    """
    probabilities = predict_probabilities(
        model, data, class_names,
        config.data.image_width, config.data.image_height,
    )
    best = max(probabilities, key=probabilities.get)
    return best, probabilities[best]
