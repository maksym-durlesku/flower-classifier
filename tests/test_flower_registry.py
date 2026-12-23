"""Tests for sharing the model. Nothing is sent to Hugging Face."""

import json
import pathlib
from types import SimpleNamespace

import pytest

from flower_classifier import flower_registry


class FakeHub:
    """Stands in for Hugging Face and remembers what was published."""

    def __init__(self):
        """Start with a repository that has one version."""
        self.tags = {"v1.0": "first-commit"}
        self.uploaded = []
        self.private = None

    def create_repo(self, repo_id, private, exist_ok):
        """Return the address of the repository."""
        self.private = private
        return f"https://huggingface.co/{repo_id}"

    def list_repo_refs(self, repo_id):
        """Return the existing versions."""
        return SimpleNamespace(
            tags=[SimpleNamespace(name=name) for name in self.tags]
        )

    def upload_folder(self, allow_patterns, **kwargs):
        """Remember which files were sent."""
        self.uploaded = allow_patterns
        return SimpleNamespace(oid="new-commit")

    def create_tag(self, repo_id, tag, revision):
        """Remember which commit belongs to the version."""
        self.tags[tag] = revision


@pytest.fixture
def hub(config, monkeypatch):
    """Replace Hugging Face and configure a repository name."""
    fake_hub = FakeHub()
    monkeypatch.setattr(flower_registry, "HfApi", lambda: fake_hub)
    config.registry.repo_id = "user/flowers"
    return fake_hub


def test_repository_name_is_required(config):
    """The user is told which setting is missing."""
    config.registry.repo_id = None

    with pytest.raises(ValueError, match="registry.repo_id"):
        flower_registry.get_repo_id(config)


def test_upload_tags_the_new_version(config, hub):
    """The version points to the uploaded files."""
    config.registry.version = "v1.1"

    url = flower_registry.upload_model(config)

    assert url == "https://huggingface.co/user/flowers/tree/v1.1"
    assert hub.tags["v1.1"] == "new-commit"
    assert "model.keras" in hub.uploaded
    assert hub.private is False


def test_published_version_is_never_replaced(config, hub):
    """An existing version stops the upload before anything is sent."""
    config.registry.version = "v1.0"

    with pytest.raises(ValueError, match="already exists"):
        flower_registry.upload_model(config)

    assert hub.uploaded == []
    assert hub.tags == {"v1.0": "first-commit"}


def test_main_downloads_the_configured_version(config, hub, monkeypatch):
    """The exact version is requested, not simply the newest one."""
    requested = {}

    def fake_download(repo_id, revision, local_dir):
        """Remember what was requested."""
        requested.update(repo_id=repo_id, revision=revision)
        return local_dir

    monkeypatch.setattr(flower_registry, "snapshot_download", fake_download)
    config.registry.version = "v1.0"

    flower_registry.main(config)

    assert requested == {"repo_id": "user/flowers", "revision": "v1.0"}


def test_missing_model_gives_a_clear_error(tmp_path):
    """The user is told how to download the model."""
    with pytest.raises(FileNotFoundError, match="flower_registry"):
        flower_registry.load_model(tmp_path)


def test_model_and_metadata_are_loaded(tmp_path, monkeypatch):
    """The metadata comes from the same folder as the model."""
    (tmp_path / "model.keras").touch()
    (tmp_path / "metadata.json").write_text(json.dumps({"version": "v1.0"}))
    monkeypatch.setattr(
        flower_registry.keras.models, "load_model",
        lambda path, compile: pathlib.Path(path).name,
    )

    model, metadata = flower_registry.load_model(tmp_path)

    assert (model, metadata) == ("model.keras", {"version": "v1.0"})


@pytest.mark.parametrize("present, downloads", [
    (None, 1), ("v0.9", 1), ("v1.0", 0),
])
def test_model_is_only_downloaded_when_needed(
    config, monkeypatch, present, downloads
):
    """A missing or different version is replaced by the configured one."""
    calls = []
    monkeypatch.setattr(
        flower_registry, "download_model", lambda config: calls.append(1)
    )
    monkeypatch.setattr(
        flower_registry, "load_model", lambda folder: ("model", {})
    )
    config.registry.version = "v1.0"
    if present:
        folder = pathlib.Path(config.registry.model_dir)
        folder.mkdir(parents=True)
        metadata = json.dumps({"version": present})
        (folder / "metadata.json").write_text(metadata)

    assert flower_registry.get_model(config) == ("model", {})
    assert len(calls) == downloads
