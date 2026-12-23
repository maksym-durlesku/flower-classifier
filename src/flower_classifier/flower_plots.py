"""Plots that show how well a model learned."""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


TEXT = "#191919"
MUTED_TEXT = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
TRAIN_COLOR = "#257de0"
VALIDATION_COLOR = "#f47230"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"]
)


def _style(axes: Axes) -> None:
    """Keep the frame and ticks in the background."""
    axes.tick_params(colors=MUTED_TEXT, length=0)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(AXIS)


def plot_learning_curves(
    history: dict[str, list[float]], frozen_epochs: int
) -> Figure:
    """Plot loss and accuracy per epoch for training and validation.

    Args:
        history: Metric values per epoch, as returned by `train_model`.
        frozen_epochs: Number of epochs before fine-tuning started.

    Returns:
        The figure with one panel per metric.
    """
    figure = Figure(figsize=(10, 4), layout="constrained")
    panels = figure.subplots(1, 2)
    epochs = range(1, len(history["loss"]) + 1)

    for axes, metric in zip(panels, ("loss", "accuracy")):
        for name, key, color in (
            ("Training", metric, TRAIN_COLOR),
            ("Validation", f"val_{metric}", VALIDATION_COLOR),
        ):
            axes.plot(
                epochs, history[key], color=color, linewidth=2, marker="o",
                markersize=5, label=name,
            )
        if frozen_epochs < len(epochs):
            axes.axvline(
                frozen_epochs + 0.5, color=MUTED_TEXT, linewidth=1,
                linestyle=":", label="Start of fine-tuning",
            )
        axes.set_title(metric.capitalize(), color=TEXT, loc="left")
        axes.set_xlabel("Epoch", color=MUTED_TEXT)
        axes.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes.grid(axis="y", color=GRID, linewidth=1)
        axes.set_axisbelow(True)
        _style(axes)
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="outside upper right", ncols=len(labels),
        frameon=False, labelcolor=MUTED_TEXT,
    )
    return figure


def plot_confusion_matrix(
    matrix: np.ndarray, class_names: list[str], title: str
) -> Figure:
    """Plot how often each class was recognized or confused.

    Args:
        matrix: Counts, with a row per true and a column per predicted class.
        class_names: Class names in the order of the rows and columns.
        title: Text above the plot.

    Returns:
        The figure. Colors show the share of each true class, numbers the
        count of photos.
    """
    shares = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    ticks = range(len(class_names))
    figure = Figure(figsize=(6.5, 5.5), layout="constrained")
    axes = figure.subplots()
    axes.pcolormesh(
        shares, cmap=BLUES, vmin=0, vmax=1, edgecolors="white", linewidth=2
    )
    for row in ticks:
        for column in ticks:
            axes.text(
                column + 0.5, row + 0.5, str(matrix[row, column]),
                ha="center", va="center",
                color="white" if shares[row, column] > 0.5 else TEXT,
            )
    axes.set_xticks([tick + 0.5 for tick in ticks], class_names)
    axes.set_yticks([tick + 0.5 for tick in ticks], class_names)
    axes.invert_yaxis()
    axes.set_aspect("equal")
    axes.set_title(title, color=TEXT, loc="left")
    axes.set_xlabel("Predicted class", color=MUTED_TEXT)
    axes.set_ylabel("True class", color=MUTED_TEXT)
    _style(axes)
    axes.spines["bottom"].set_visible(False)
    return figure


def plot_mistakes(
    mistakes: list[tuple[np.ndarray, str, str, float]], columns: int = 4
) -> Figure:
    """Show photos that were classified wrong.

    Args:
        mistakes: The image, true class, predicted class and probability of
            the predicted class of every mistake.
        columns: Number of photos next to each other.

    Returns:
        The figure with one photo per mistake.
    """
    rows = max(1, -(-len(mistakes) // columns))
    figure = Figure(figsize=(columns * 2.5, rows * 2.9), layout="constrained")
    panels = figure.subplots(rows, columns, squeeze=False).flatten()
    for axes in panels:
        axes.set_axis_off()
    for axes, (image, true, predicted, probability) in zip(panels, mistakes):
        axes.imshow(image)
        axes.set_title(
            f"{predicted} ({probability:.0%})\nreally: {true}",
            color=TEXT, fontsize=10, loc="left",
        )
    return figure
