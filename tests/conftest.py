"""Shared fixtures: a tiny synthetic dataset, so tests need no download."""

import pathlib

import cv2
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

CONFIG_DIR = pathlib.Path(__file__).parents[1] / "conf"
CLASS_NAMES = ["daisy", "roses"]
IMAGES_PER_CLASS = 10


def load_config(*overrides: str) -> DictConfig:
    """Load the project configuration, optionally with overrides."""
    with initialize_config_dir(str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name="config", overrides=list(overrides))


def create_images(root: pathlib.Path) -> None:
    """Create a dataset folder with a few random images per class."""
    rng = np.random.default_rng(seed=0)
    for class_name in CLASS_NAMES:
        class_dir = root / class_name
        class_dir.mkdir(parents=True)
        for index in range(IMAGES_PER_CLASS):
            image = rng.integers(0, 256, size=(60, 80, 3), dtype=np.uint8)
            cv2.imwrite(str(class_dir / f"{index}.jpg"), image)


@pytest.fixture
def config(tmp_path, monkeypatch):
    """Load a configuration that stays offline and inside a temp folder."""
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.chdir(tmp_path)
    return load_config(
        f"paths.data_dir={tmp_path}/data",
        "model.backbone.weights=null",
        "model.epochs=1",
        "fine_tuning.epochs=1",
        f"mlflow.tracking_uri=sqlite:///{tmp_path}/mlflow.db",
        "augmentation.copies_per_image=2",
        "sample.class_name=roses",
    )


@pytest.fixture
def flowers_dir(tmp_path):
    """Create a folder that looks like the downloaded photos."""
    root = tmp_path / "flower_photos"
    create_images(root)
    return root


@pytest.fixture
def prepared_config(config):
    """Load the configuration, with all three sets already on disk."""
    for split in ("train", "val", "test"):
        create_images(pathlib.Path(config.paths.processed_dir) / split)
    config.model.num_classes = len(CLASS_NAMES)
    return config
