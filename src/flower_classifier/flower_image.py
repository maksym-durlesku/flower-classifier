"""Read, resize and save photos, in one way for training and predicting."""

import pathlib

import cv2
import numpy as np


def decode_image(data: bytes) -> np.ndarray:
    """Turn the content of an image file into pixels.

    Args:
        data: The content of a JPEG, PNG or other common image file.

    Returns:
        The image, with colors in RGB order.

    Raises:
        ValueError: If the content is not a readable image.
    """
    if not data:
        raise ValueError("Not a readable image")
    try:
        image = cv2.imdecode(
            np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR
        )
    except cv2.error as error:
        raise ValueError("Not a readable image, or too large") from error
    if image is None:
        raise ValueError("Not a readable image")
    # OpenCV reads colors as BGR, but the model is trained on RGB.
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize an image to an exact size.

    Args:
        image: The original image.
        width: The new width in pixels.
        height: The new height in pixels.

    Returns:
        The resized image.
    """
    shrinks = image.shape[1] > width and image.shape[0] > height
    # INTER_AREA averages pixels, which keeps detail when shrinking a photo.
    interpolation = cv2.INTER_AREA if shrinks else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=interpolation)


def save_png(image: np.ndarray, path: pathlib.Path) -> None:
    """Save an image without losing quality.

    Args:
        image: The image, with colors in RGB order.
        path: Path of the new file.
    """
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
