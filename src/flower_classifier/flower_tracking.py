"""Record training runs in MLflow."""

import pathlib
import urllib.error
import urllib.request

import mlflow
import numpy as np
import tensorflow as tf
import yaml
from mlflow.models import infer_signature
from omegaconf import DictConfig, OmegaConf
from tensorflow import keras


def connect(config: DictConfig) -> None:
    """Select the MLflow server and experiment.

    Args:
        config: The project configuration.

    Raises:
        ConnectionError: If the MLflow server is not running. Without this
            check MLflow keeps retrying for minutes.
    """
    uri = config.mlflow.tracking_uri
    if uri.startswith("http"):
        try:
            urllib.request.urlopen(f"{uri}/health", timeout=5).close()
        except (urllib.error.URLError, TimeoutError) as error:
            raise ConnectionError(
                f"No MLflow server at {uri}. Start it in another terminal: "
                "mlflow ui --port 5001"
            ) from error
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(config.mlflow.experiment_name)


def flatten(settings: dict, prefix: str = "") -> dict[str, object]:
    """Turn nested settings into one level with dotted names.

    Args:
        settings: Nested settings.
        prefix: Text to put before every name.

    Returns:
        The settings, for example `{"model.epochs": 10}`.
    """
    flat = {}
    for key, value in settings.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def get_data_version(config: DictConfig) -> str:
    """Return the DVC checksum of the dataset.

    Args:
        config: The project configuration.

    Returns:
        The checksum, or "untracked" if the dataset is not in DVC.
    """
    dvc_file = pathlib.Path(f"{config.paths.processed_dir}.dvc")
    if not dvc_file.exists():
        return "untracked"
    return yaml.safe_load(dvc_file.read_text())["outs"][0]["md5"]


def log_settings(config: DictConfig) -> None:
    """Record all settings and the dataset version in the active run.

    Args:
        config: The project configuration.
    """
    settings = OmegaConf.to_container(config, resolve=True)
    mlflow.log_params(flatten(settings))
    mlflow.log_dict(settings, "config.yaml")
    mlflow.set_tag("data_version", get_data_version(config))


def log_history(history: dict[str, list[float]]) -> None:
    """Record the metrics of every epoch in the active run.

    Args:
        history: Metric values per epoch, as returned by `train_model`.
    """
    for name, values in history.items():
        for epoch, value in enumerate(values, start=1):
            mlflow.log_metric(f"epoch_{name}", value, step=epoch)


def log_model(
    model: keras.Model, class_names: list[str], config: DictConfig
) -> None:
    """Store the model and its class names in the active run.

    Args:
        model: The trained model.
        class_names: Class names, in the order of the model outputs.
        config: The project configuration.
    """
    example = np.zeros(
        (1, config.data.image_height, config.data.image_width, 3),
        dtype=np.float32,
    )
    mlflow.tensorflow.log_model(
        model,
        name="model",
        signature=infer_signature(example, model.predict(example, verbose=0)),
        pip_requirements=[
            f"tensorflow=={tf.__version__}",
            f"numpy=={np.__version__}",
        ],
        metadata={"class_names": class_names},
    )
