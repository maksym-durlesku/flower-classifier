# Flower Classifier

[![Tests](https://github.com/maksym-durlesku/flower-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/maksym-durlesku/flower-classifier/actions/workflows/tests.yml)
[![Build Docker Image](https://github.com/maksym-durlesku/flower-classifier/actions/workflows/build.yml/badge.svg)](https://github.com/maksym-durlesku/flower-classifier/actions/workflows/build.yml)
[![Security](https://github.com/maksym-durlesku/flower-classifier/actions/workflows/security.yml/badge.svg)](https://github.com/maksym-durlesku/flower-classifier/actions/workflows/security.yml)

MLOps project that classifies a flower photo as daisy, dandelion, roses,
sunflowers or tulips, using transfer learning on MobileNetV2.

**Website:** <https://flower-web-596290221190.europe-west1.run.app>. It stops when
nobody uses it, so the first visit can take a little longer.

**Model:** <https://huggingface.co/MaksymDurlesku/flower-classifier>, 91.1%
accuracy on photos it has never seen.

```mermaid
flowchart LR
    photos["Photos<br>DVC"] --> training["Training and tuning<br>Hydra, Optuna, MLflow"]
    training --> model["Published model<br>Hugging Face"]
    code["Code<br>GitHub"] --> tests["Style check and tests<br>GitHub Actions"]
    tests --> image["Container image<br>Docker Hub"]
    model --> image
    image --> website["Website<br>Google Cloud Run"]
```

## Setup

Requires Python 3.13.

```bash
python3.13 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements-test.txt
pip install -e .
```

## Usage

Run the commands from the project folder.

Download the photos and build the dataset:

```bash
python -m flower_classifier.flower_data
```

Start the MLflow server in a second terminal and leave it running:

```bash
mlflow ui --port 5001
```

Train the model. The run appears at <http://127.0.0.1:5001>:

```bash
python -m flower_classifier.flower_model
```

## Changes to the starter scripts

The project started from two provided scripts, `flower_data.py` and
`flower_model.py`. They are in the first commit. The main changes:

| Starter script | Now |
|----------------|-----|
| Copies of a photo were made before the photos were divided, so variations of one photo could be in both sets | Photos are divided first, and only training photos get copies |
| Training and validation set only | A separate test set for one final check |
| Trained on RGB colors, but predicted with BGR: red and blue were swapped | One function reads every photo, for training and for predicting |
| MobileNetV2 received pixel values from 0 to 255, but expects -1 to 1 | The scaling is a layer of the model |
| Random rotation and crop | Also flip, zoom, brightness and contrast |
| Always 10 epochs, with default settings | Dropout, early stopping, fine-tuning and tuned settings |
| Copies saved as JPEG, which lowers the quality again | Saved as PNG |
| Settings in the code | Settings in `conf/`, with Hydra |
| The trained model was lost when the script ended | Every run is in MLflow, and the best model is published |

## Data

The dataset is TensorFlow's `flower_photos`: 3,670 photos from Flickr in five
classes, licensed under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).
The photographers are listed in `data/raw/flower_photos/LICENSE.txt`. Three
exact duplicates are dropped and the rest is divided per class:

| Set   | Original photos | Augmented copies | Used for                    |
|-------|-----------------|------------------|-----------------------------|
| train | 2,568           | 12,840           | training                    |
| val   | 551             | 0                | choosing the best settings  |
| test  | 548             | 0                | one final check of accuracy |

The photos are divided **before** augmentation. Otherwise variations of the
same photo would be in both the training and the test set, and the accuracy
would look better than it is.

Every training photo gets five copies with a random flip, rotation, zoom, crop,
brightness and contrast. The images are saved as PNG: saving a JPEG again would
lower the quality compared to the photos that users upload.

The data is versioned with [DVC](https://dvc.org). Git only stores the small
`data/*.dvc` files; the images are in a local DVC remote, the folder
`mlops-dvc-storage` next to the project. After changing the data:

```bash
dvc add data/raw data/processed
dvc push
```

Get the images that belong to the current version of the code:

```bash
dvc pull
```

Without access to the DVC remote, run `python -m flower_classifier.flower_data`
to build the dataset again.

## Model and training

The model is MobileNetV2, pretrained on ImageNet, with new layers on top.
Training has two phases:

1. The pretrained part is frozen and only the new layers are trained. The
   output of the frozen part is calculated once for all images, which makes
   the epochs in this phase very fast.
2. Fine-tuning: the last 60 layers of MobileNetV2 are also adjusted, with a
   very low learning rate.

Both phases stop early when the validation accuracy no longer improves, and
keep the weights of the best epoch.

Pixel scaling is a layer of the model itself, so a prediction always uses the
same preprocessing as the training.

## Hyperparameter tuning

The settings in `conf/config.yaml` were chosen in two steps, always by the
accuracy on the validation set. Every trial is stored in MLflow.

1. **New layers, with Optuna.** 30 trials for the learning rate, the dropout
   and the layer sizes. Optuna's TPE sampler learns from earlier trials which
   values are promising. Fine-tuning is skipped, so a trial takes about 10
   seconds.

   ```bash
   python -m flower_classifier.flower_model --config-name=sweep
   ```

2. **Fine-tuning, with a grid search.** Four combinations of learning rate and
   number of unfrozen layers. This takes about half an hour.

   ```bash
   python -m flower_classifier.flower_model --config-name=sweep_fine_tuning
   ```

## Evaluation

The run with the best validation accuracy is checked on the test set:

```bash
python -m flower_classifier.flower_evaluate
```

This adds to the MLflow run: the accuracy with a 95% confidence interval,
precision, recall and F1 score per class, the confusion matrix, and the photos
that were classified wrong with the most confidence. Add
`evaluation.run_id=<id>` to check another run.

The test set is not used for any choice. Otherwise the result would be too
optimistic.

### Results

| Set        | Photos | Accuracy | F1 score |
|------------|--------|----------|----------|
| Validation | 551    | 92.4%    | 0.92     |
| **Test**   | 548    | **91.1%** | **0.91** |

The 95% confidence interval of the test accuracy is 88.4% to 93.2%. Validation
is slightly higher because the settings were chosen on that set.

| Class      | Precision | Recall | F1 score |
|------------|-----------|--------|----------|
| daisy      | 0.94      | 0.93   | 0.93     |
| dandelion  | 0.93      | 0.93   | 0.93     |
| roses      | 0.88      | 0.92   | 0.90     |
| sunflowers | 0.90      | 0.90   | 0.90     |
| tulips     | 0.91      | 0.87   | 0.89     |

## Model registry

The best model is shared on the [Hugging Face Hub](https://huggingface.co).
Every version has a tag, such as `v1.0`, and never changes. Set the repository
and version in `conf/config.yaml` under `registry`.

Build the folder `models/flower-classifier` without uploading anything:

```bash
python -m flower_classifier.flower_publish
```

It contains the model without its training state, `metadata.json` (class names,
image size, test results, MLflow run and dataset version), a model card and the
confusion matrix. Log in once with a write token, then publish:

```bash
hf auth login
python -m flower_classifier.flower_publish registry.upload=true
```

Download the configured version, for example on another computer:

```bash
python -m flower_classifier.flower_registry
```

## Web app

Start the web app and open <http://127.0.0.1:8000>:

```bash
uvicorn flower_classifier.flower_web:app --port 8000
```

Training is not needed for this. The app downloads the configured model from
Hugging Face when it is not in `models/flower-classifier` yet. Add `--reload`
during development to restart after every change.

| Address    | Purpose                                                     |
|------------|-------------------------------------------------------------|
| `/`        | Page to upload a photo and see the predicted flower         |
| `/predict` | The same prediction for other programs, as JSON             |
| `/health`  | Shows that the app works, and the model version             |
| `/metrics` | Number of predictions and refused files, probability and duration, for Prometheus |
| `/docs`    | Documentation of the API, made by FastAPI                   |

```bash
curl -F "file=@photo.jpg" http://127.0.0.1:8000/predict
```

- **Another model:** set the environment variable `MODEL_VERSION`, for example
  to `v1.1`. The code does not change. Class names and image size come with the
  model.
- **Safe start:** the app only starts when the model is loaded and has made a
  test prediction, so a broken version does not reach visitors.
- **Uploads:** files over 10 MB, huge images and other file types are refused
  with a clear message. Photos are not stored.
- **Logging:** every prediction is logged as one line of JSON, without the photo
  or its file name.

## Docker

Build an image with the web app and the model, and run it:

```bash
docker build -t flower-web .
docker run --rm -p 8000:8000 flower-web
```

Then open <http://127.0.0.1:8000>. Python and the packages are not needed on
the computer itself. Run another published model with
`-e MODEL_VERSION=v1.1`; it is downloaded when the container starts.

- The image is built in two stages from `python:3.13-slim`, and the packages
  are installed before the code is copied, so a code change does not install
  them again.
- `.dockerignore` only lets the files of the web app through. Photos, training
  code and secrets stay out of the image.
- The app runs without administrator rights, and Docker checks `/health`.

## Experiment tracking

Every run is stored in MLflow with:

- all settings, and the DVC checksum of the dataset;
- loss and accuracy per epoch, validation accuracy and F1 score;
- plots of the learning curves and the confusion matrix;
- the trained model, including its class names.

Port 5001 is used because macOS often occupies MLflow's default port 5000. To
use another port, change `mlflow.tracking_uri` in `conf/config.yaml`. MLflow
sends anonymous usage statistics; set `MLFLOW_DISABLE_TELEMETRY=true` to turn
that off.

## Configuration

All paths and parameters are in `conf/config.yaml`, managed with
[Hydra](https://hydra.cc). Change a value for one run on the command line:

```bash
python -m flower_classifier.flower_model model.epochs=5
```

Or use a set of changes from `conf/experiment/`:

```bash
python -m flower_classifier.flower_model +experiment=quick_test
```

| Experiment    | Purpose                                             |
|---------------|-----------------------------------------------------|
| `quick_test`  | One epoch with a small model, to check that it runs |
| `deeper_head` | Two dense layers instead of one                     |

Add `--cfg job` to print the resulting configuration without running anything.
Hydra saves the log and configuration of every run in `outputs/`.

## Tests and code style

```bash
flake8 src tests
pytest
```

Tests use small generated images, so they need no dataset or internet access.
Test coverage must stay at 75% or higher.

## Automation

GitHub Actions does the following, see `.github/workflows/`:

| Workflow    | When                                  | What                          |
|-------------|---------------------------------------|-------------------------------|
| `tests.yml` | After every push                      | Code style, unit tests and coverage |
| `build.yml` | After successful tests on `main`      | Builds the container image, lets it classify a photo of a sunflower, and pushes it to Docker Hub |
| `deploy.yml` | By hand: Actions, Deploy to Cloud Run, Run workflow | Runs the image on Google Cloud Run and lets the website classify the same photo |
| `security.yml` | After every push and every Monday | Looks for known security problems in the packages of the web app |

An image is only published when the tests and the prediction are right. It gets
the tag `latest` and the id of the commit, so an earlier version can always be
used again: enter that id as the tag when starting `deploy.yml`.

The workflows need three secrets in GitHub, under **Settings, Secrets and
variables, Actions**:

- `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`: an access token of Docker Hub with
  the permissions Read & Write.
- `GCP_CREDENTIALS`: the JSON key of a Google Cloud service account with the
  roles Cloud Run Admin and Service Account User. The Cloud Run Admin API must be
  active in that project.

The test photo is by
[Ally Aubry](https://www.flickr.com/photos/allyaubryphotography/2694860538/),
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).

## Project structure

```
.github/workflows/       tests, builds and deployment on GitHub
conf/
    config.yaml          default paths and parameters
    sweep*.yaml          hyperparameter searches
    experiment/          one YAML file per experiment
models/                  published model (on Hugging Face, not in Git)
data/                    images (in DVC) and their .dvc files (in Git)
src/flower_classifier/
    flower_data.py       download, split, augment and load the dataset
    flower_model.py      build, train and evaluate the model
    flower_evaluate.py   check the best model on the test set
    flower_image.py      read, resize and save photos
    flower_predict.py    classify a single photo
    flower_publish.py    prepare the best model for Hugging Face
    flower_registry.py   upload, download and load the published model
    model_card.md        template of the model card
    flower_plots.py      learning curves and confusion matrix
    flower_tracking.py   record runs in MLflow
    flower_web.py        web app
    templates/, static/  page, style and script of the web app
tests/                   unit tests
Dockerfile               recipe for the container with the web app
requirements.txt         packages to run the application
requirements-train.txt   extra packages to prepare data and train
requirements-test.txt    extra packages for development and testing
pyproject.toml           project metadata and pytest settings
```
