"""Download, split, augment and load the flower photos dataset."""

import hashlib
import logging
import pathlib
import shutil

import hydra
import numpy as np
import tensorflow as tf
from omegaconf import DictConfig
from tensorflow import keras
from tensorflow.keras import layers

from flower_classifier.flower_image import (
    decode_image,
    resize_image,
    save_png,
)


SPLITS = ("train", "val", "test")

logger = logging.getLogger(__name__)


def download_flowers_data(config: DictConfig) -> pathlib.Path:
    """Download the flower photos dataset, unless it is already on disk.

    Args:
        config: The project configuration.

    Returns:
        The directory with one subfolder of images per class.
    """
    raw_dir = pathlib.Path(config.paths.raw_dir)
    flowers_data = raw_dir / config.data.name
    if flowers_data.exists():
        logger.info("Using the photos already in %s", flowers_data)
        return flowers_data

    # Keras silently downloads to a temporary folder if this does not exist.
    raw_dir.parent.mkdir(parents=True, exist_ok=True)
    keras.utils.get_file(
        raw_dir.name,
        origin=config.data.url,
        untar=True,
        cache_dir=str(raw_dir.parent),
        cache_subdir="",
    )
    # Keras keeps the archive next to the extracted folder.
    raw_dir.with_name(f"{raw_dir.name}_archive").unlink()
    logger.info("Original photos are in %s", flowers_data)
    return flowers_data


def split_images(
    flowers_data: pathlib.Path, config: DictConfig
) -> dict[str, dict[str, list[pathlib.Path]]]:
    """Divide the original photos over a training, validation and test set.

    Every class is divided separately, so all sets have the same class
    balance. Exact copies of a photo are dropped, so the same photo can never
    be in two sets.

    Args:
        flowers_data: Directory with one subfolder of images per class.
        config: The project configuration.

    Returns:
        The image paths per set and per class name.

    Raises:
        ValueError: If the configured shares do not add up to 1.
    """
    shares = config.data.splits
    if not np.isclose(sum(shares[split] for split in SPLITS), 1):
        raise ValueError(f"data.splits must add up to 1, got {shares}")

    rng = np.random.default_rng(config.seed)
    split_paths = {split: {} for split in SPLITS}
    seen = set()
    duplicates = 0
    for class_dir in sorted(d for d in flowers_data.iterdir() if d.is_dir()):
        unique = []
        for image_path in sorted(class_dir.iterdir()):
            digest = hashlib.sha256(image_path.read_bytes()).digest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            unique.append(image_path)

        shuffled = [unique[i] for i in rng.permutation(len(unique))]
        train_end = round(len(unique) * shares.train)
        val_end = train_end + round(len(unique) * shares.val)
        split_paths["train"][class_dir.name] = shuffled[:train_end]
        split_paths["val"][class_dir.name] = shuffled[train_end:val_end]
        split_paths["test"][class_dir.name] = shuffled[val_end:]

    logger.info("Dropped %d duplicate photos", duplicates)
    return split_paths


def build_augmentation(config: DictConfig) -> keras.Sequential:
    """Build the random changes used to create extra training images.

    Args:
        config: The project configuration.

    Returns:
        A model that turns a batch of images into augmented images.
    """
    settings = config.augmentation
    return keras.Sequential(
        [
            layers.RandomFlip(settings.flip_mode),
            layers.RandomRotation(settings.rotation_factor),
            layers.RandomZoom(settings.zoom_factor),
            layers.RandomCrop(
                config.data.image_height, config.data.image_width
            ),
            layers.RandomBrightness(settings.brightness_factor),
            layers.RandomContrast(settings.contrast_factor),
        ],
        name="data_augmentation",
    )


def augment_image(
    image: np.ndarray, augmentation: keras.Sequential, config: DictConfig
) -> np.ndarray:
    """Create the configured number of random variations of one image.

    Args:
        image: The original image.
        augmentation: The model from `build_augmentation`.
        config: The project configuration.

    Returns:
        A batch of augmented images in the model input size.
    """
    margin = config.augmentation.crop_margin
    enlarged = resize_image(
        image,
        config.data.image_width + margin,
        config.data.image_height + margin,
    )
    batch = np.stack([enlarged] * config.augmentation.copies_per_image)
    augmented = augmentation(batch.astype(np.float32), training=True).numpy()
    return np.clip(augmented, 0, 255).astype(np.uint8)


def prepare_dataset(
    flowers_data: pathlib.Path, config: DictConfig
) -> pathlib.Path:
    """Write the training, validation and test set to disk.

    The photos are divided first and only the training photos are augmented.
    This keeps variations of one photo out of the validation and test set,
    which would make the accuracy look better than it is. The images are saved
    as PNG, because saving a JPEG again would lower the quality compared to
    the photos that are uploaded to the application.

    Args:
        flowers_data: Directory with one subfolder of images per class.
        config: The project configuration.

    Returns:
        The directory with a subfolder for each set.
    """
    processed_dir = pathlib.Path(config.paths.processed_dir)
    size = config.data.image_width, config.data.image_height
    keras.utils.set_random_seed(config.seed)
    augmentation = build_augmentation(config)
    has_copies = config.augmentation.copies_per_image > 0

    for split, classes in split_images(flowers_data, config).items():
        # Remove images of an earlier run, made with other settings.
        shutil.rmtree(processed_dir / split, ignore_errors=True)
        for class_name, image_paths in classes.items():
            class_dir = processed_dir / split / class_name
            class_dir.mkdir(parents=True)
            for image_path in image_paths:
                try:
                    image = decode_image(image_path.read_bytes())
                except ValueError:
                    logger.warning("Skipped unreadable file %s", image_path)
                    continue
                save_png(
                    resize_image(image, *size),
                    class_dir / f"{image_path.stem}.png",
                )
                if split != "train" or not has_copies:
                    continue
                copies = augment_image(image, augmentation, config)
                for i, augmented in enumerate(copies):
                    name = f"{image_path.stem}_aug{i}.png"
                    save_png(augmented, class_dir / name)
        logger.info(
            "%s: %d original photos",
            split,
            sum(len(image_paths) for image_paths in classes.values()),
        )

    logger.info("Dataset saved to %s", processed_dir)
    return processed_dir


def load_split(
    config: DictConfig, split: str
) -> tuple[tf.data.Dataset, list[str]]:
    """Load one set as batches of images and labels.

    The dataset must already be on disk, either from `dvc pull` or from
    `python -m flower_classifier.flower_data`.

    Args:
        config: The project configuration.
        split: Which set to load: "train", "val" or "test".

    Returns:
        The batches, shuffled for training only, and the list of class names.
    """
    dataset = keras.utils.image_dataset_from_directory(
        pathlib.Path(config.paths.processed_dir) / split,
        shuffle=split == "train",
        seed=config.seed,
        image_size=(config.data.image_height, config.data.image_width),
        batch_size=config.data.batch_size,
    )
    return dataset, dataset.class_names


def load_datasets(
    config: DictConfig,
) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Load the sets used during training.

    The test set is left out on purpose: it is only for the final evaluation.

    Args:
        config: The project configuration.

    Returns:
        The training set, the validation set and the list of class names.
    """
    train_set, image_cat = load_split(config, "train")
    validation_set, _ = load_split(config, "val")
    logger.info("Classes: %s", image_cat)
    return train_set, validation_set, image_cat


@hydra.main(
    version_base="1.3", config_path="../../conf", config_name="config"
)
def main(config: DictConfig) -> None:
    """Download the flower photos and build the dataset on disk.

    Args:
        config: The project configuration, filled in by Hydra.
    """
    flowers_data = download_flowers_data(config)
    prepare_dataset(flowers_data, config)


if __name__ == "__main__":
    main()
