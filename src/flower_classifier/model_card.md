---
{{ card_data }}
---

# Flower Classifier

Classifies a photo of a flower as one of {{ metadata.class_names | length }}
classes: {{ metadata.class_names | join(", ") }}.

The model is MobileNetV2, pretrained on ImageNet, with new layers on top. The
new layers were trained first, then the last layers of MobileNetV2 were
fine-tuned. It was made for an MLOps course project.

## Results

Measured on {{ metadata.test_photos }} test photos that were not used for
training or for choosing the settings:

- accuracy: **{{ "%.1f" | format(metadata.test_accuracy * 100) }}%**
  (95% confidence interval {{ "%.1f" | format(metadata.test_accuracy_low * 100) }}% to {{ "%.1f" | format(metadata.test_accuracy_high * 100) }}%)
- F1 score, averaged over the classes: **{{ "%.2f" | format(metadata.test_f1_macro) }}**

| Class | Precision | Recall | F1 score |
|-------|-----------|--------|----------|
{%- for name in metadata.class_names %}
| {{ name }} | {{ "%.2f" | format(report[name]["precision"]) }} | {{ "%.2f" | format(report[name]["recall"]) }} | {{ "%.2f" | format(report[name]["f1-score"]) }} |
{%- endfor %}

![Confusion matrix](confusion_matrix.png)

## How to use

The input is an RGB photo of {{ metadata.image_height }} x {{ metadata.image_width }}
pixels with values from 0 to 255. Pixel scaling is part of the model.

```python
import json
import pathlib

import keras
import numpy as np
from huggingface_hub import snapshot_download

folder = pathlib.Path(
    snapshot_download("{{ repo_id }}", revision="{{ metadata.version }}")
)
model = keras.models.load_model(folder / "model.keras", compile=False)
class_names = json.loads((folder / "metadata.json").read_text())["class_names"]

photo = keras.utils.load_img(
    "photo.jpg", target_size=({{ metadata.image_height }}, {{ metadata.image_width }})
)
pixels = keras.utils.img_to_array(photo)[np.newaxis]
probabilities = model.predict(pixels)[0]
print(class_names[probabilities.argmax()], probabilities.max())
```

## Training data

TensorFlow's `flower_photos`: photos from Flickr, licensed under
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The photographers
are listed in the `LICENSE.txt` of the
[dataset](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz).
The photos themselves are not in this repository.

## Limitations

- The model only knows {{ metadata.class_names | length }} classes. A photo of anything else also gets
  one of these names.
- The probability is often too high. It can be close to 100% for a wrong
  answer, so do not read it as certainty.
- Some photos in the dataset have a wrong or unclear label.

## Version

| | |
|---|---|
| Version | `{{ metadata.version }}` |
| MLflow run | `{{ metadata.mlflow_run_id }}` |
| Dataset (DVC) | `{{ metadata.data_version }}` |
