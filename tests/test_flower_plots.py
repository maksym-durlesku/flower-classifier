"""Tests for the plots."""

import numpy as np

from flower_classifier import flower_plots

HISTORY = {
    "loss": [1.0, 0.5, 0.4],
    "val_loss": [1.1, 0.7, 0.6],
    "accuracy": [0.5, 0.7, 0.8],
    "val_accuracy": [0.4, 0.6, 0.7],
}


def test_learning_curves_mark_the_start_of_fine_tuning():
    """The marker is only drawn when there was a second phase."""
    with_marker = flower_plots.plot_learning_curves(HISTORY, 2)
    without_marker = flower_plots.plot_learning_curves(HISTORY, 3)

    assert [len(axes.lines) for axes in with_marker.axes] == [3, 3]
    assert [len(axes.lines) for axes in without_marker.axes] == [2, 2]


def test_confusion_matrix_shows_the_counts():
    """Every cell shows a number, also for a class without photos."""
    matrix = np.array([[8, 2], [0, 0]])

    figure = flower_plots.plot_confusion_matrix(matrix, ["a", "b"], "Title")

    texts = [text.get_text() for text in figure.axes[0].texts]
    assert texts == ["8", "2", "0", "0"]


def test_mistakes_show_the_predicted_and_true_class():
    """Every mistake has a title and unused panels stay empty."""
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    figure = flower_plots.plot_mistakes([(image, "roses", "tulips", 0.8)] * 5)

    titles = [axes.get_title(loc="left") for axes in figure.axes]
    assert titles == ["tulips (80%)\nreally: roses"] * 5 + [""] * 3
