"""Tests for reading and resizing photos."""

import struct
import zlib

import cv2
import numpy as np
import pytest

from flower_classifier import flower_image


def test_colors_are_in_rgb_order():
    """A red photo is red for the model, not blue."""
    red_bgr = np.zeros((50, 70, 3), dtype=np.uint8)
    red_bgr[:, :, 2] = 255
    data = cv2.imencode(".png", red_bgr)[1].tobytes()

    image = flower_image.decode_image(data)

    assert image[0, 0].tolist() == [255, 0, 0]


@pytest.mark.parametrize("data", [b"", b"not an image"])
def test_other_content_is_rejected(data):
    """Empty and unknown files give a clear error."""
    with pytest.raises(ValueError, match="Not a readable image"):
        flower_image.decode_image(data)


def test_huge_image_in_a_small_file_is_rejected():
    """The size in the file header is checked before memory is used."""
    def chunk(name, content):
        """Create one part of a PNG file."""
        return (
            struct.pack(">I", len(content)) + name + content
            + struct.pack(">I", zlib.crc32(name + content))
        )

    size = struct.pack(">IIBBBBB", 40000, 40000, 8, 2, 0, 0, 0)
    data = (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", size)
        + chunk(b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b"")
    )

    with pytest.raises(ValueError, match="too large"):
        flower_image.decode_image(data)


@pytest.mark.parametrize("shape", [(400, 600, 3), (50, 70, 3), (400, 50, 3)])
def test_resize_gives_the_exact_size(shape):
    """Large, small and narrow photos all get the asked size."""
    image = np.zeros(shape, dtype=np.uint8)

    assert flower_image.resize_image(image, 180, 160).shape == (160, 180, 3)


def test_saving_keeps_every_pixel(tmp_path):
    """Reading a saved image gives the same pixels and colors."""
    rng = np.random.default_rng(seed=0)
    image = rng.integers(0, 256, size=(20, 30, 3), dtype=np.uint8)

    flower_image.save_png(image, tmp_path / "image.png")

    data = (tmp_path / "image.png").read_bytes()
    np.testing.assert_array_equal(flower_image.decode_image(data), image)
