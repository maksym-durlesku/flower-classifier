"""Tests for the Hydra configuration files."""

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from tests.conftest import CONFIG_DIR, load_config

EXPERIMENTS = sorted(p.stem for p in (CONFIG_DIR / "experiment").glob("*"))


def test_command_line_override_replaces_the_default():
    """A single value can be changed without touching the YAML file."""
    assert load_config().model.epochs != 3
    assert load_config("model.epochs=3").model.epochs == 3


def test_paths_follow_the_data_dir():
    """Moving the data folder moves every folder below it."""
    paths = load_config("paths.data_dir=/elsewhere").paths

    assert paths.raw_dir == "/elsewhere/raw"
    assert paths.processed_dir == "/elsewhere/processed"


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_experiment_only_changes_existing_settings(name):
    """An experiment changes values, and a typo in a key is caught."""
    default = load_config()
    experiment = load_config(f"+experiment={name}")

    assert experiment != default
    assert _keys(experiment) == _keys(default)


@pytest.mark.parametrize("name", ["sweep", "sweep_fine_tuning"])
def test_sweep_searches_existing_settings(name):
    """Every searched parameter exists in the configuration."""
    with initialize_config_dir(str(CONFIG_DIR), version_base="1.3"):
        sweep = compose(config_name=name, return_hydra_config=True)

    assert sweep.hydra.sweeper.params
    for parameter in sweep.hydra.sweeper.params:
        assert OmegaConf.select(sweep, parameter) is not None


def _keys(config, prefix=""):
    """Return the dotted names of all settings."""
    if not OmegaConf.is_dict(config):
        return {prefix}
    return set().union(
        *(_keys(config[key], f"{prefix}.{key}") for key in config)
    )
