"""Measure how good a trained model is."""

import logging
import pathlib

import hydra
import mlflow
import numpy as np
import tensorflow as tf
from omegaconf import DictConfig
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tensorflow import keras

from flower_classifier import flower_plots, flower_tracking
from flower_classifier.flower_data import load_split
from flower_classifier.flower_image import decode_image


logger = logging.getLogger(__name__)


def predict_dataset(
    model: keras.Model, dataset: tf.data.Dataset
) -> tuple[np.ndarray, np.ndarray]:
    """Predict all images of a set with a fixed order.

    Args:
        model: The trained model.
        dataset: Batches of images and labels, not shuffled.

    Returns:
        The true label of every image and the predicted probability per class.
    """
    labels = np.concatenate([batch_labels for _, batch_labels in dataset])
    return labels, model.predict(dataset, verbose=0)


def calculate_metrics(
    labels: np.ndarray, probabilities: np.ndarray
) -> tuple[dict[str, float], np.ndarray]:
    """Compare predictions with the true labels.

    Args:
        labels: The true label of every image.
        probabilities: The predicted probability per image and class.

    Returns:
        The accuracy and the F1 score averaged over the classes, and the
        confusion matrix.
    """
    predictions = probabilities.argmax(axis=1)
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1_macro": float(f1_score(labels, predictions, average="macro")),
    }
    matrix = confusion_matrix(
        labels, predictions, labels=range(probabilities.shape[1])
    )
    return metrics, matrix


def accuracy_interval(correct: int, total: int) -> tuple[float, float]:
    """Estimate the accuracy on new photos of the same kind.

    A test set is a sample, so the measured accuracy is partly luck.

    Args:
        correct: Number of right predictions.
        total: Number of photos.

    Returns:
        The lower and upper limit of the 95% confidence interval.
    """
    interval = binomtest(correct, total).proportion_ci(method="wilson")
    return float(interval.low), float(interval.high)


def find_best_run(config: DictConfig) -> str:
    """Find the run with the best validation accuracy.

    Only runs with a stored model that used the current dataset count.

    Args:
        config: The project configuration.

    Returns:
        The MLflow run id.

    Raises:
        LookupError: If there is no such run.
    """
    version = flower_tracking.get_data_version(config)
    runs = mlflow.search_runs(
        experiment_names=[config.mlflow.experiment_name],
        filter_string=(
            "attributes.status = 'FINISHED' "
            "and params.`mlflow.log_model` = 'True' "
            f"and tags.data_version = '{version}'"
        ),
        order_by=["metrics.val_accuracy DESC", "metrics.val_f1_macro DESC"],
        max_results=1,
        output_format="list",
    )
    if not runs:
        raise LookupError("No trained model for the current dataset")
    return runs[0].info.run_id


@hydra.main(
    version_base="1.3", config_path="../../conf", config_name="config"
)
def main(config: DictConfig) -> float:
    """Check one model on the test set and add the results to its run.

    Args:
        config: The project configuration, filled in by Hydra.

    Returns:
        The accuracy on the test set.
    """
    flower_tracking.connect(config)
    run_id = config.evaluation.run_id or find_best_run(config)
    model_uri = f"runs:/{run_id}/model"
    model = mlflow.tensorflow.load_model(model_uri)
    test_set, class_names = load_split(config, "test")
    file_paths = [pathlib.Path(path) for path in test_set.file_paths]

    labels, probabilities = predict_dataset(model, test_set)
    metrics, matrix = calculate_metrics(labels, probabilities)
    low, high = accuracy_interval(int(np.trace(matrix)), len(labels))
    predictions = probabilities.argmax(axis=1)
    report = {
        "target_names": class_names,
        "labels": range(len(class_names)),
        "zero_division": 0,
    }
    logger.info(
        "Run %s on %d test photos: accuracy %.1f%% (95%% interval "
        "%.1f%% - %.1f%%)\n%s",
        run_id, len(labels), metrics["accuracy"] * 100, low * 100, high * 100,
        classification_report(labels, predictions, **report),
    )

    # Start with the mistakes the model was most certain about.
    certainty = probabilities.max(axis=1)
    mistakes = np.flatnonzero(predictions != labels)
    mistakes = mistakes[np.argsort(-certainty[mistakes])]
    mistakes = mistakes[:config.evaluation.shown_mistakes]

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({
            **{f"test_{name}": value for name, value in metrics.items()},
            "test_accuracy_low": low,
            "test_accuracy_high": high,
        })
        mlflow.log_dict(
            classification_report(
                labels, predictions, output_dict=True, **report
            ),
            "test_report.json",
        )
        mlflow.log_figure(
            flower_plots.plot_confusion_matrix(
                matrix, class_names, "Test photos per class"
            ),
            "plots/confusion_matrix_test.png",
        )
        mlflow.log_figure(
            flower_plots.plot_mistakes([
                (
                    decode_image(file_paths[i].read_bytes()),
                    class_names[labels[i]],
                    class_names[predictions[i]],
                    float(certainty[i]),
                )
                for i in mistakes
            ]),
            "plots/mistakes_test.png",
        )
    return metrics["accuracy"]


if __name__ == "__main__":
    main()
