"""Prepare the best model for Hugging Face, and publish it."""

import json
import logging
import pathlib
import shutil

import hydra
import mlflow
from huggingface_hub import EvalResult, ModelCard, ModelCardData
from omegaconf import DictConfig

from flower_classifier import flower_registry, flower_tracking
from flower_classifier.flower_evaluate import find_best_run


CARD_TEMPLATE = pathlib.Path(__file__).with_name("model_card.md")

logger = logging.getLogger(__name__)


def create_model_card(metadata: dict, report: dict, repo_id: str) -> str:
    """Describe the model for people who want to use it.

    Args:
        metadata: The metadata that is published with the model.
        report: Precision, recall and F1 score per class on the test set.
        repo_id: The name of the Hugging Face repository.

    Returns:
        The model card in Markdown, with a header that Hugging Face reads.
    """
    results = [
        EvalResult(
            task_type="image-classification",
            dataset_type="flower_photos",
            dataset_name="TensorFlow flower_photos",
            dataset_split="test",
            metric_type=metric,
            metric_value=round(metadata[f"test_{name}"], 4),
        )
        for metric, name in (("accuracy", "accuracy"), ("f1", "f1_macro"))
    ]
    card_data = ModelCardData(
        model_name="flower-classifier",
        language="en",
        license="apache-2.0",
        library_name="keras",
        pipeline_tag="image-classification",
        tags=["mobilenetv2", "transfer-learning", "flowers"],
        eval_results=results,
    )
    return str(ModelCard.from_template(
        card_data,
        template_path=str(CARD_TEMPLATE),
        metadata=metadata,
        report=report,
        repo_id=repo_id,
    ))


def build_model_folder(config: DictConfig, run_id: str) -> pathlib.Path:
    """Collect everything that is published in one folder.

    Args:
        config: The project configuration.
        run_id: The MLflow run with the model.

    Returns:
        The folder with the model, metadata, model card and plot.

    Raises:
        LookupError: If the model was not checked on the test set yet.
    """
    metrics = mlflow.get_run(run_id).data.metrics
    if "test_accuracy" not in metrics:
        raise LookupError(
            "Check the model on the test set first: "
            "python -m flower_classifier.flower_evaluate"
        )
    model_uri = f"runs:/{run_id}/model"
    model_info = mlflow.models.get_model_info(model_uri)
    report = mlflow.artifacts.load_dict(f"runs:/{run_id}/test_report.json")
    metadata = {
        "version": config.registry.version,
        "class_names": model_info.metadata["class_names"],
        "image_height": config.data.image_height,
        "image_width": config.data.image_width,
        "test_photos": int(report["macro avg"]["support"]),
        **{
            name: value for name, value in metrics.items()
            if name.startswith("test_")
        },
        "mlflow_run_id": run_id,
        "data_version": flower_tracking.get_data_version(config),
    }

    folder = pathlib.Path(config.registry.model_dir)
    folder.mkdir(parents=True, exist_ok=True)
    # Without the training state the file is much smaller.
    model = mlflow.tensorflow.load_model(
        model_uri, keras_model_kwargs={"compile": False}
    )
    model.save(folder / flower_registry.MODEL_FILE)
    (folder / flower_registry.METADATA_FILE).write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    repo_id = config.registry.repo_id or "<user>/flower-classifier"
    (folder / flower_registry.CARD_FILE).write_text(
        create_model_card(metadata, report, repo_id)
    )
    shutil.copy(
        mlflow.artifacts.download_artifacts(
            f"runs:/{run_id}/plots/confusion_matrix_test.png"
        ),
        folder / flower_registry.PLOT_FILE,
    )
    return folder


@hydra.main(
    version_base="1.3", config_path="../../conf", config_name="config"
)
def main(config: DictConfig) -> None:
    """Build the model folder, and upload it if that is requested.

    Args:
        config: The project configuration, filled in by Hydra.
    """
    flower_tracking.connect(config)
    run_id = config.evaluation.run_id or find_best_run(config)
    folder = build_model_folder(config, run_id)
    logger.info("Model of run %s is ready in %s", run_id, folder)
    if config.registry.upload:
        logger.info("Published: %s", flower_registry.upload_model(config))
    else:
        logger.info("Nothing uploaded. Add registry.upload=true to publish")


if __name__ == "__main__":
    main()
