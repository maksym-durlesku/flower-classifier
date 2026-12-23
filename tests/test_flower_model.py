"""Tests for model building, training and evaluation."""

from types import SimpleNamespace

import mlflow
import numpy as np
import pytest
from tensorflow import keras

from flower_classifier import flower_model
from flower_classifier.flower_data import load_datasets


def test_model_outputs_probabilities_for_five_classes(config):
    """The output is one probability distribution per image."""
    model = flower_model.build_model(config)
    batch = np.zeros((2, 180, 180, 3), dtype=np.float32)

    probabilities = model.predict(batch, verbose=0)

    assert probabilities.shape == (2, 5)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=1e-5)


def test_model_scales_pixels_for_the_backbone(config):
    """Pixels from 0 to 255 reach the backbone as -1 to 1."""
    model = flower_model.build_model(config)
    pixels = np.array([0, 127.5, 255], dtype=np.float32)

    scaled = model.layers[1](pixels)

    np.testing.assert_allclose(scaled, [-1, 0, 1], atol=1e-6)


def test_model_follows_the_configuration(config):
    """Layer sizes and learning rate are read from the configuration."""
    config.model.dense_units = [32, 16]
    config.model.optimizer.learning_rate = 0.005

    model = flower_model.build_model(config)

    units = [
        layer.units for layer in model.layers[-1].layers
        if isinstance(layer, keras.layers.Dense)
    ]
    assert units == [32, 16, 5]
    np.testing.assert_allclose(model.optimizer.learning_rate, 0.005)


def test_backbone_is_frozen_at_first(config):
    """Only the kernels and biases of the two new layers are trained."""
    model = flower_model.build_model(config)

    assert len(model.trainable_weights) == 4


def test_fine_tuning_unfreezes_only_the_last_layers(config):
    """Batch normalization stays frozen and the learning rate drops."""
    model = flower_model.build_model(config)

    flower_model.unfreeze_top_layers(model, config)

    backbone_layers = model.layers[2].layers
    trainable = [layer.trainable for layer in backbone_layers]
    normalization = [
        layer.trainable for layer in backbone_layers
        if isinstance(layer, keras.layers.BatchNormalization)
    ]
    assert not any(trainable[:-config.fine_tuning.unfrozen_layers])
    assert any(trainable)
    assert not any(normalization)
    np.testing.assert_allclose(
        model.optimizer.learning_rate, config.fine_tuning.learning_rate
    )


def test_features_give_the_same_predictions_as_images(prepared_config):
    """Training on stored features is equal to training on the images."""
    model = flower_model.build_model(prepared_config)
    _, validation_set, _ = load_datasets(prepared_config)

    features, labels = flower_model.extract_features(model, validation_set)

    np.testing.assert_allclose(
        model.layers[-1].predict(features, verbose=0),
        model.predict(validation_set, verbose=0),
        atol=1e-5,
    )
    assert labels.tolist() == [0] * 10 + [1] * 10


def test_features_are_reused_between_trials(prepared_config, monkeypatch):
    """A second trial on the same data skips the slow calculation."""
    train_set, validation_set, _ = load_datasets(prepared_config)
    model = flower_model.build_model(prepared_config)
    calls = []

    def fake_extract(model, dataset):
        """Count the calls instead of calculating features."""
        calls.append(dataset)
        return len(calls)

    monkeypatch.setattr(flower_model, "extract_features", fake_extract)
    monkeypatch.setattr(flower_model, "_feature_cache", {})
    arguments = (model, train_set, validation_set, prepared_config)

    assert flower_model.get_features(*arguments) == (1, 2)
    prepared_config.model.dropout = 0.1
    assert flower_model.get_features(*arguments) == (1, 2)
    prepared_config.data.image_width = 100
    assert flower_model.get_features(*arguments) == (3, 4)


def test_training_continues_with_fine_tuning(prepared_config):
    """The history contains the epochs of both phases."""
    train_set, validation_set, _ = load_datasets(prepared_config)
    model = flower_model.build_model(prepared_config)

    history, frozen_epochs = flower_model.train_model(
        model, train_set, validation_set, prepared_config
    )

    assert frozen_epochs == 1
    assert len(history["accuracy"]) == len(history["val_accuracy"]) == 2


@pytest.mark.parametrize("accuracy, is_kept", [(1.1, True), (-1.0, False)])
def test_fine_tuning_is_only_kept_when_better(
    prepared_config, monkeypatch, accuracy, is_kept
):
    """The weights from before fine-tuning return if those were better."""
    train_set, validation_set, _ = load_datasets(prepared_config)
    model = flower_model.build_model(prepared_config)
    weights_before = []

    def fake_fit(*args, **kwargs):
        """Change all weights and report a fixed validation accuracy."""
        weights_before.extend(model.get_weights())
        model.set_weights([w + 1 for w in model.get_weights()])
        return SimpleNamespace(history={
            "loss": [0.0], "accuracy": [0.0], "val_loss": [0.0],
            "val_accuracy": [accuracy],
        })

    monkeypatch.setattr(model, "fit", fake_fit)

    flower_model.train_model(
        model, train_set, validation_set, prepared_config
    )

    change = 1 if is_kept else 0
    for after, before in zip(
        model.get_weights(), weights_before, strict=True
    ):
        np.testing.assert_array_equal(after, before + change)


def test_main_records_the_whole_run(prepared_config):
    """Settings, metrics, plots and a usable model end up in MLflow."""
    accuracy = flower_model.main(prepared_config)

    run = mlflow.search_runs(
        experiment_names=["flower-classifier"], output_format="list"
    )[0]
    assert run.data.metrics["val_accuracy"] == accuracy
    assert run.data.params["model.epochs"] == "1"
    assert run.data.tags["data_version"] == "untracked"
    client = mlflow.MlflowClient()
    plots = [f.path for f in client.list_artifacts(run.info.run_id, "plots")]
    assert plots == [
        "plots/confusion_matrix_val.png", "plots/learning_curves.png"
    ]
    epochs = client.get_metric_history(run.info.run_id, "epoch_val_loss")
    assert [metric.step for metric in epochs] == [1, 2]
    model = mlflow.tensorflow.load_model(f"runs:/{run.info.run_id}/model")
    assert model.output_shape == (None, 5)
