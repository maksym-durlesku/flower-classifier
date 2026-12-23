"""Tests for measuring the quality of a model."""

import mlflow
import numpy as np
import pytest

from flower_classifier import flower_evaluate, flower_model, flower_tracking


def test_metrics_match_an_example_worked_out_by_hand():
    """Accuracy, F1 score and matrix are correct."""
    labels = np.array([0, 0, 1, 1])
    probabilities = np.eye(2)[[0, 0, 1, 0]]

    metrics, matrix = flower_evaluate.calculate_metrics(labels, probabilities)

    assert metrics["accuracy"] == 0.75
    np.testing.assert_allclose(metrics["f1_macro"], (0.8 + 2 / 3) / 2)
    assert matrix.tolist() == [[2, 0], [1, 1]]


def test_interval_gets_smaller_with_more_photos():
    """More photos give more certainty about the accuracy."""
    few = flower_evaluate.accuracy_interval(9, 10)
    many = flower_evaluate.accuracy_interval(900, 1000)

    assert few[0] < many[0] < 0.9 < many[1] < few[1]


def test_best_run_needs_a_model_for_the_current_data(config):
    """Runs without a model or with other data are ignored."""
    flower_tracking.connect(config)
    with pytest.raises(LookupError):
        flower_evaluate.find_best_run(config)

    for name, accuracy, stored, version in (
        ("good", 0.8, True, "untracked"),
        ("worse", 0.7, True, "untracked"),
        ("no model", 0.9, False, "untracked"),
        ("old data", 0.9, True, "other"),
    ):
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_param("mlflow.log_model", stored)
            mlflow.log_metric("val_accuracy", accuracy)
            mlflow.set_tag("data_version", version)
        if name == "good":
            expected = run.info.run_id

    assert flower_evaluate.find_best_run(config) == expected


def test_main_adds_test_results_to_the_run(prepared_config):
    """The best model is evaluated and the results are stored with it."""
    prepared_config.fine_tuning.epochs = 0
    flower_model.main(prepared_config)

    accuracy = flower_evaluate.main(prepared_config)

    run_id = flower_evaluate.find_best_run(prepared_config)
    client = mlflow.MlflowClient()
    metrics = client.get_run(run_id).data.metrics
    assert metrics["test_accuracy"] == accuracy
    assert metrics["test_accuracy_low"] <= accuracy
    assert metrics["test_accuracy_high"] >= accuracy
    plots = [f.path for f in client.list_artifacts(run_id, "plots")]
    assert "plots/confusion_matrix_test.png" in plots
    assert "plots/mistakes_test.png" in plots
