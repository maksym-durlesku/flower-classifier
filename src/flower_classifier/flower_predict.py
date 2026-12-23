"""Classify a flower photo with a trained model."""

import numpy as np
from omegaconf import DictConfig
from tensorflow import keras

from flower_classifier.flower_image import decode_image, resize_image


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
    image = resize_image(
        decode_image(data), config.data.image_width, config.data.image_height
    )
    probabilities = model.predict(image[np.newaxis], verbose=0)[0]
    best = int(np.argmax(probabilities))
    return class_names[best], float(probabilities[best])
