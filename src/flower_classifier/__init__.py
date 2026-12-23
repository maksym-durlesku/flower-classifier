"""Flower photo classifier: data preparation, training and serving."""

import os


# A small file can contain a huge image that fills the memory. OpenCV reads
# this limit when it is first imported, which TensorFlow already does. The
# limit is 100 million pixels, enough for photos of almost any phone.
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "100000000")
