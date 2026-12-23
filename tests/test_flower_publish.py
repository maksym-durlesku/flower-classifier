"""Tests for preparing the model that is published."""

import mlflow
import numpy as np
import pytest
from huggingface_hub import ModelCard

from flower_classifier import (
    flower_evaluate,
    flower_model,
    flower_publish,
    flower_registry,
)


@pytest.fixture
def trained_config(prepared_config):
    """Train a small model, without checking it on the test set."""
    prepared_config.fine_tuning.epochs = 0
    flower_model.main(prepared_config)
    return prepared_config


def test_model_must_be_checked_on_the_test_set(trained_config):
    """A model card without test results is not possible."""
    with pytest.raises(LookupError, match="flower_evaluate"):
        flower_publish.main(trained_config)


def test_folder_has_the_same_model_and_a_card(trained_config, monkeypatch):
    """The published model predicts the same as the one in MLflow."""
    uploads = []
    monkeypatch.setattr(
        flower_registry, "upload_model", lambda config: uploads.append(1)
    )
    accuracy = flower_evaluate.main(trained_config)

    flower_publish.main(trained_config)

    folder = trained_config.registry.model_dir
    model, metadata = flower_registry.load_model(folder)
    run_id = flower_evaluate.find_best_run(trained_config)
    original = mlflow.tensorflow.load_model(f"runs:/{run_id}/model")
    images = np.random.default_rng(0).uniform(0, 255, (2, 180, 180, 3))
    np.testing.assert_allclose(
        model.predict(images, verbose=0),
        original.predict(images, verbose=0),
        rtol=1e-5,
    )
    assert metadata["class_names"] == ["daisy", "roses"]
    assert metadata["test_accuracy"] == accuracy

    card = ModelCard.load(f"{folder}/README.md")
    assert card.data.eval_results[0].metric_value == round(accuracy, 4)
    assert "| roses |" in card.text
    assert uploads == []


def test_upload_only_happens_on_request(trained_config, monkeypatch):
    """Publishing needs registry.upload=true."""
    uploads = []
    monkeypatch.setattr(
        flower_registry, "upload_model", lambda config: uploads.append(1)
    )
    flower_evaluate.main(trained_config)
    trained_config.registry.upload = True

    flower_publish.main(trained_config)

    assert uploads == [1]
