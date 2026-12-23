"""Share the model through Hugging Face, and load it again.

This module does not need MLflow, so the web app can use it.
"""

import json
import logging
import pathlib

import hydra
from huggingface_hub import HfApi, snapshot_download
from omegaconf import DictConfig
from tensorflow import keras


CARD_FILE = "README.md"
METADATA_FILE = "metadata.json"
MODEL_FILE = "model.keras"
PLOT_FILE = "confusion_matrix.png"

logger = logging.getLogger(__name__)


def get_repo_id(config: DictConfig) -> str:
    """Return the name of the Hugging Face repository.

    Args:
        config: The project configuration.

    Returns:
        The name, for example `user/flower-classifier`.

    Raises:
        ValueError: If no name is configured.
    """
    if not config.registry.repo_id:
        raise ValueError(
            "Set registry.repo_id in conf/config.yaml, for example "
            "user/flower-classifier"
        )
    return config.registry.repo_id


def upload_model(config: DictConfig) -> str:
    """Upload the model folder and mark it with the version tag.

    Needs a Hugging Face token: run `hf auth login` once, or set HF_TOKEN.

    Args:
        config: The project configuration.

    Returns:
        The web address of this version.

    Raises:
        ValueError: If this version already exists. A published version never
            changes, so the web app always gets the model it asked for.
    """
    repo_id, version = get_repo_id(config), config.registry.version
    api = HfApi()
    repo = api.create_repo(
        repo_id, private=config.registry.private, exist_ok=True
    )
    if version in [tag.name for tag in api.list_repo_refs(repo_id).tags]:
        raise ValueError(
            f"Version {version} already exists. Increase registry.version"
        )
    commit = api.upload_folder(
        repo_id=repo_id,
        folder_path=config.registry.model_dir,
        allow_patterns=[CARD_FILE, METADATA_FILE, MODEL_FILE, PLOT_FILE],
        commit_message=f"Publish model {version}",
    )
    api.create_tag(repo_id, tag=version, revision=commit.oid)
    return f"{repo}/tree/{version}"


def download_model(config: DictConfig) -> pathlib.Path:
    """Download the configured version of the model.

    Args:
        config: The project configuration.

    Returns:
        The folder with the model files.
    """
    return pathlib.Path(snapshot_download(
        get_repo_id(config),
        revision=config.registry.version,
        local_dir=config.registry.model_dir,
    ))


def get_model(config: DictConfig) -> tuple[keras.Model, dict]:
    """Load the configured version, and download it only when needed.

    Args:
        config: The project configuration.

    Returns:
        The model and its metadata, such as the class names.
    """
    metadata_file = pathlib.Path(config.registry.model_dir) / METADATA_FILE
    version = None
    if metadata_file.exists():
        version = json.loads(metadata_file.read_text())["version"]
    if version != config.registry.version:
        logger.info("Downloading model %s", config.registry.version)
        download_model(config)
    return load_model(config.registry.model_dir)


def load_model(model_dir: str | pathlib.Path) -> tuple[keras.Model, dict]:
    """Load a model that is ready to classify photos.

    Args:
        model_dir: The folder with the model files.

    Returns:
        The model and its metadata, such as the class names.

    Raises:
        FileNotFoundError: If the folder does not contain a model.
    """
    model_dir = pathlib.Path(model_dir)
    if not (model_dir / MODEL_FILE).exists():
        raise FileNotFoundError(
            f"No model in {model_dir}. Download it first: "
            "python -m flower_classifier.flower_registry"
        )
    metadata = json.loads((model_dir / METADATA_FILE).read_text())
    model = keras.models.load_model(model_dir / MODEL_FILE, compile=False)
    return model, metadata


@hydra.main(
    version_base="1.3", config_path="../../conf", config_name="config"
)
def main(config: DictConfig) -> None:
    """Download the model from Hugging Face.

    Args:
        config: The project configuration, filled in by Hydra.
    """
    folder = download_model(config)
    logger.info("Model %s is in %s", config.registry.version, folder)


if __name__ == "__main__":
    main()
