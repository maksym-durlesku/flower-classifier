"""Tests for recording runs in MLflow."""

import pathlib

import pytest

from flower_classifier import flower_tracking


def test_missing_server_gives_a_clear_error(config):
    """The user is told how to start MLflow instead of waiting."""
    config.mlflow.tracking_uri = "http://127.0.0.1:1"

    with pytest.raises(ConnectionError, match="mlflow ui"):
        flower_tracking.connect(config)


def test_flatten_makes_dotted_names():
    """Nested settings become separate MLflow parameters."""
    flat = flower_tracking.flatten({"a": {"b": {"c": 1}, "d": [2]}, "e": 3})

    assert flat == {"a.b.c": 1, "a.d": [2], "e": 3}


def test_data_version_comes_from_dvc(config):
    """The checksum in the .dvc file identifies the dataset."""
    assert flower_tracking.get_data_version(config) == "untracked"
    dvc_file = pathlib.Path(f"{config.paths.processed_dir}.dvc")
    dvc_file.parent.mkdir(parents=True)
    dvc_file.write_text("outs:\n- md5: abc123.dir\n  path: processed\n")

    assert flower_tracking.get_data_version(config) == "abc123.dir"
