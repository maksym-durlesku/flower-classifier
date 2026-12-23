"""Build and train the flower classification model."""

import logging
import pathlib

import hydra
import mlflow
import numpy as np
import tensorflow as tf
from hydra.utils import instantiate
from omegaconf import DictConfig
from tensorflow import keras
from tensorflow.keras import layers

from flower_classifier import flower_plots, flower_tracking
from flower_classifier.flower_data import load_datasets
from flower_classifier.flower_evaluate import (
    calculate_metrics,
    predict_dataset,
)
from flower_classifier.flower_predict import predict_image


logger = logging.getLogger(__name__)

# Backbone output of the last used dataset, shared by all trials of a sweep
_feature_cache: dict[str, tuple] = {}


def build_model(config: DictConfig) -> keras.Model:
    """Build and compile the transfer-learning model.

    Args:
        config: The project configuration. The preprocessing, backbone and
            optimizer are created from their `_target_` entries.

    Returns:
        The compiled model, with three layers after the input: preprocessing,
        frozen backbone and head. It takes RGB images with pixel values from
        0 to 255.
    """
    settings = config.model
    image_shape = (config.data.image_height, config.data.image_width, 3)
    backbone = instantiate(settings.backbone, input_shape=image_shape)
    backbone.trainable = False

    head = keras.Sequential(name="head")
    head.add(keras.Input(shape=backbone.output_shape[1:]))
    head.add(layers.Dropout(settings.dropout))
    for units in settings.dense_units:
        head.add(layers.Dense(units, activation=settings.activation))
        head.add(layers.Dropout(settings.dropout))
    head.add(
        layers.Dense(
            settings.num_classes, activation=settings.output_activation
        )
    )

    inputs = keras.Input(shape=image_shape)
    outputs = instantiate(settings.preprocessing)(inputs)
    # training=False keeps the batch normalization statistics of ImageNet,
    # also during fine-tuning.
    outputs = head(backbone(outputs, training=False))
    model = keras.Model(inputs, outputs, name="flower_classifier")
    compile_model(model, instantiate(settings.optimizer), config)
    return model


def compile_model(
    model: keras.Model,
    optimizer: keras.optimizers.Optimizer,
    config: DictConfig,
) -> None:
    """Prepare the model for training.

    Args:
        model: The model to compile.
        optimizer: The optimizer to train with.
        config: The project configuration.
    """
    model.compile(
        optimizer=optimizer,
        loss=config.model.loss,
        metrics=list(config.model.metrics),
    )


def unfreeze_top_layers(model: keras.Model, config: DictConfig) -> None:
    """Make the last backbone layers trainable, with a low learning rate.

    Args:
        model: The model from `build_model`.
        config: The project configuration.
    """
    _, _, backbone, _ = model.layers
    backbone.trainable = True
    first_unfrozen = len(backbone.layers) - config.fine_tuning.unfrozen_layers
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= first_unfrozen and not isinstance(
            layer, layers.BatchNormalization
        )
    optimizer = instantiate(
        config.model.optimizer, learning_rate=config.fine_tuning.learning_rate
    )
    compile_model(model, optimizer, config)


def extract_features(
    model: keras.Model, dataset: tf.data.Dataset
) -> tuple[np.ndarray, np.ndarray]:
    """Run all images through the frozen part of the model.

    Args:
        model: The model from `build_model`.
        dataset: Batches of images and labels.

    Returns:
        The backbone output and the label of every image.
    """
    _, preprocessing, backbone, _ = model.layers
    extractor = keras.Sequential([preprocessing, backbone])
    features, labels = [], []
    for images, batch_labels in dataset:
        features.append(extractor.predict_on_batch(images))
        labels.append(batch_labels)
    return np.concatenate(features), np.concatenate(labels)


def get_features(
    model: keras.Model,
    train_set: tf.data.Dataset,
    validation_set: tf.data.Dataset,
    config: DictConfig,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return the features of both sets, calculated once per sweep.

    Args:
        model: The model from `build_model`, with an unchanged backbone.
        train_set: Batches of training images and labels.
        validation_set: Batches of validation images and labels.
        config: The project configuration.

    Returns:
        Features and labels of the training set and of the validation set.
    """
    key = str((
        config.data, config.model.preprocessing, config.model.backbone,
        config.paths.processed_dir, flower_tracking.get_data_version(config),
    ))
    if key not in _feature_cache:
        _feature_cache.clear()
        _feature_cache[key] = (
            extract_features(model, train_set),
            extract_features(model, validation_set),
        )
    return _feature_cache[key]


def train_model(
    model: keras.Model,
    train_set: tf.data.Dataset,
    validation_set: tf.data.Dataset,
    config: DictConfig,
) -> tuple[dict[str, list[float]], int]:
    """Train the new layers first, then fine-tune the last backbone layers.

    As long as the backbone is frozen, its output for an image never changes.
    The first phase therefore calculates it once instead of every epoch.

    Args:
        model: The compiled model.
        train_set: Batches of training images and labels.
        validation_set: Batches used to measure progress after each epoch.
        config: The project configuration.

    Returns:
        Loss and accuracy per epoch, and the number of epochs that were done
        before fine-tuning started.
    """
    head = model.layers[-1]
    compile_model(head, instantiate(config.model.optimizer), config)
    (features, labels), validation_features = get_features(
        model, train_set, validation_set, config
    )
    history = head.fit(
        features,
        labels,
        batch_size=config.data.batch_size,
        validation_data=validation_features,
        epochs=config.model.epochs,
        callbacks=[instantiate(config.early_stopping)],
    ).history
    frozen_epochs = len(history["loss"])
    if config.fine_tuning.epochs == 0:
        return history, frozen_epochs

    monitor = config.early_stopping.monitor
    pick_best = max if config.early_stopping.mode == "max" else min
    earlier_best, earlier_weights = (
        pick_best(history[monitor]), model.get_weights()
    )
    unfreeze_top_layers(model, config)
    fine_history = model.fit(
        train_set,
        validation_data=validation_set,
        epochs=frozen_epochs + config.fine_tuning.epochs,
        initial_epoch=frozen_epochs,
        callbacks=[
            instantiate(
                config.early_stopping, patience=config.fine_tuning.patience
            )
        ],
    ).history
    fine_best = pick_best(fine_history[monitor])
    if pick_best(fine_best, earlier_best) != fine_best:
        logger.info("Fine-tuning did not help, keeping the earlier weights")
        model.set_weights(earlier_weights)

    merged = {name: history[name] + fine_history[name] for name in history}
    return merged, frozen_epochs


@hydra.main(
    version_base="1.3", config_path="../../conf", config_name="config"
)
def main(config: DictConfig) -> float:
    """Train a model and record the run in MLflow.

    Args:
        config: The project configuration, filled in by Hydra.

    Returns:
        The accuracy on the validation set.
    """
    flower_tracking.connect(config)
    keras.backend.clear_session()  # forget the models of earlier trials
    keras.utils.set_random_seed(config.seed)
    train_set, validation_set, class_names = load_datasets(config)

    with mlflow.start_run(run_name=config.mlflow.run_name):
        flower_tracking.log_settings(config)
        model = build_model(config)
        history, frozen_epochs = train_model(
            model, train_set, validation_set, config
        )
        metrics, matrix = calculate_metrics(
            *predict_dataset(model, validation_set)
        )
        logger.info("Validation: %s", metrics)

        flower_tracking.log_history(history)
        mlflow.log_metrics(
            {f"val_{name}": value for name, value in metrics.items()}
        )
        mlflow.log_figure(
            flower_plots.plot_learning_curves(history, frozen_epochs),
            "plots/learning_curves.png",
        )
        mlflow.log_figure(
            flower_plots.plot_confusion_matrix(
                matrix, class_names, "Validation photos per class"
            ),
            "plots/confusion_matrix_val.png",
        )
        if config.mlflow.log_model:
            flower_tracking.log_model(model, class_names, config)

    sample_dir = pathlib.Path(config.paths.processed_dir) / "test"
    sample_images = sorted((sample_dir / config.sample.class_name).iterdir())
    predicted, probability = predict_image(
        model,
        sample_images[config.sample.index].read_bytes(),
        class_names,
        config,
    )
    logger.info(
        "Sample photo of %s: predicted %s (%.0f%%)",
        config.sample.class_name, predicted, probability * 100,
    )
    return metrics["accuracy"]


if __name__ == "__main__":
    main()
