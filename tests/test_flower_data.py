"""Tests for dataset preparation."""

import pathlib
import shutil
import tarfile

import cv2
import numpy as np
import pytest

from flower_classifier import flower_data
from flower_classifier.flower_image import decode_image, resize_image


def _names(folder):
    """Return the sorted file names in a folder."""
    return sorted(p.name for p in pathlib.Path(folder).iterdir())


def test_download_extracts_once_into_the_raw_dir(
    config, flowers_dir, tmp_path
):
    """The photos end up in the configured folder and are then reused."""
    archive = tmp_path / "photos.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(flowers_dir, arcname="flower_photos")
    config.data.url = archive.as_uri()

    result = flower_data.download_flowers_data(config)

    assert result == pathlib.Path(config.paths.raw_dir) / "flower_photos"
    assert _names(result) == ["daisy", "roses"]
    assert _names(config.paths.data_dir) == ["raw"]
    archive.unlink()
    assert flower_data.download_flowers_data(config) == result


def test_split_divides_every_class_without_overlap(config, flowers_dir):
    """Each photo is in exactly one set, in the configured shares."""
    config.data.splits = {"train": 0.6, "val": 0.2, "test": 0.2}

    splits = flower_data.split_images(flowers_dir, config)

    for class_name in ("daisy", "roses"):
        sizes = [len(splits[s][class_name]) for s in flower_data.SPLITS]
        assert sizes == [6, 2, 2]
    paths = [p for classes in splits.values() for c in classes.values()
             for p in c]
    assert len(paths) == len(set(paths)) == 20


def test_split_is_repeatable_and_depends_on_the_seed(config, flowers_dir):
    """The same seed gives the same sets, another seed gives others."""
    first = flower_data.split_images(flowers_dir, config)

    assert flower_data.split_images(flowers_dir, config) == first
    config.seed += 1
    assert flower_data.split_images(flowers_dir, config) != first


def test_split_drops_copies_of_the_same_photo(config, flowers_dir):
    """A photo stored under two names is only used once."""
    shutil.copy(
        flowers_dir / "daisy" / "0.jpg", flowers_dir / "daisy" / "copy.jpg"
    )

    splits = flower_data.split_images(flowers_dir, config)

    assert sum(len(splits[s]["daisy"]) for s in flower_data.SPLITS) == 10


def test_split_rejects_shares_that_do_not_add_up(config, flowers_dir):
    """Wrong shares give an error instead of silently losing photos."""
    config.data.splits.train = 0.5

    with pytest.raises(ValueError, match="add up to 1"):
        flower_data.split_images(flowers_dir, config)


def test_augmentation_makes_different_images(config):
    """The copies have the model input size and are not all the same."""
    rng = np.random.default_rng(seed=0)
    image = rng.integers(0, 256, size=(60, 80, 3), dtype=np.uint8)
    augmentation = flower_data.build_augmentation(config)

    copies = flower_data.augment_image(image, augmentation, config)

    assert copies.shape == (2, 180, 180, 3)
    assert copies.dtype == np.uint8
    assert not np.array_equal(copies[0], copies[1])


def test_only_training_photos_are_augmented(config, flowers_dir):
    """Validation and test sets contain original photos only."""
    output_dir = flower_data.prepare_dataset(flowers_dir, config)

    stems = {}
    for split in flower_data.SPLITS:
        files = _names(output_dir / split / "daisy")
        stems[split] = {name.split("_")[0].split(".")[0] for name in files}
        copies = [name for name in files if "_aug" in name]
        assert len(copies) == (2 * len(stems[split]) if split == "train"
                               else 0)
    assert not stems["train"] & (stems["val"] | stems["test"])
    assert not stems["val"] & stems["test"]
    image = cv2.imread(str(next((output_dir / "val" / "daisy").iterdir())))
    assert image.shape == (180, 180, 3)


def test_saved_images_equal_what_the_application_sees(config, flowers_dir):
    """Preparing and predicting give exactly the same pixels."""
    output_dir = flower_data.prepare_dataset(flowers_dir, config)

    saved = next((output_dir / "val" / "daisy").iterdir())
    original = flowers_dir / "daisy" / f"{saved.stem}.jpg"
    np.testing.assert_array_equal(
        decode_image(saved.read_bytes()),
        resize_image(decode_image(original.read_bytes()), 180, 180),
    )


def test_running_again_leaves_no_old_images(config, flowers_dir):
    """Copies made with earlier settings are removed."""
    flower_data.prepare_dataset(flowers_dir, config)
    config.augmentation.copies_per_image = 0

    output_dir = flower_data.prepare_dataset(flowers_dir, config)

    assert not list(output_dir.glob("*/*/*_aug*"))


def test_prepare_skips_files_that_are_not_images(config, flowers_dir):
    """Unreadable files are ignored instead of crashing the run."""
    (flowers_dir / "daisy" / "notes.txt").write_text("not an image")

    output_dir = flower_data.prepare_dataset(flowers_dir, config)

    assert not list(output_dir.glob("*/*/notes*"))


def test_load_datasets_returns_training_and_validation(prepared_config):
    """The batch size comes from the configuration."""
    prepared_config.data.batch_size = 15

    train_set, validation_set, class_names = flower_data.load_datasets(
        prepared_config
    )

    assert class_names == ["daisy", "roses"]
    assert [len(labels) for _, labels in train_set] == [15, 5]
    assert [len(labels) for _, labels in validation_set] == [15, 5]


def test_test_set_keeps_a_fixed_order(prepared_config):
    """Predictions on the test set can be matched to files."""
    test_set, _ = flower_data.load_split(prepared_config, "test")

    labels = np.concatenate([labels for _, labels in test_set])
    assert labels.tolist() == [0] * 10 + [1] * 10
