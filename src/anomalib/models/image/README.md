# Anomalib Image Models

## 📝 Description

This sub-package contains the models for handling image datasets in anomalib.

The anomalib.models.image subpackage provides:

- Classes and functions to define image anomaly models.
- Models for image-based anomaly classification, detection or segmentation.

## ⚠️ Note

The models in anomalib.models.image can also handle video datasets by converting them to frame-based image datasets.
This feature allows the application of the same models and techniques to video data.

## 💡 Examples

<details>
<summary>Using the EfficientAd model on an Image Dataset such as Visa</summary>

```python
# Import the necessary modules
from anomalib.data import Visa
from anomalib.models import EfficientAd
from anomalib.engine import Engine

# Load the ViSA dataset, model and engine.
# EfficientAd requires a training batch size of 1.
datamodule = Visa(train_batch_size=1)
model = EfficientAd()
engine = Engine()

# Train the model
engine.train(model, datamodule)
```

</details>

<details>
<summary>Using the EfficientAd model on a Video Dataset such as Avenue</summary>

To use an image model to train on a video dataset, we need to convert the video dataset to a frame-based image dataset. To do this, we could use `clip_length_in_frames=1` when loading the dataset.

```python
# Import the necessary modules
from anomalib.data import Avenue
from anomalib.models import EfficientAd
from anomalib.engine import Engine

# Load the folder, model and engine.
# Set the clip_length_in_frames to 1 to convert the video dataset to a
#   frame-based image dataset.
# EfficientAd requires a training batch size of 1.
datamodule = Avenue(clip_length_in_frames=1, train_batch_size=1)
model = EfficientAd()
engine = Engine()

# Train the model
engine.train(model, datamodule)
```

</details>

<details>
<summary>Using the OvCoast model for open-vocabulary anomaly segmentation</summary>

[OV-COAST](https://arxiv.org/abs/2612.15289) adapts an open-vocabulary segmentation model (CAT-Seg/SAN
family, CLIP backbone) for anomaly segmentation: a pixel-balanced log-sum-exp loss is applied only to
the segmentation head while the CLIP backbone stays frozen, and the head is trained on unconstrained
background/void data. At inference the target class vocabulary is swapped to segment anomalies
zero-shot in new domains.

```python
# Import the necessary modules
from anomalib.data import MVTecAD
from anomalib.models import OvCoast
from anomalib.engine import Engine

# Load the dataset, model and engine.
datamodule = MVTecAD()
model = OvCoast()
engine = Engine()

# Adapt the segmentation head on background data.
engine.train(model, datamodule)

# Optionally swap the inference-time vocabulary to retarget the segmentation.
model.model.set_vocabulary(
    background_prompt="a photo of a plain background",
    anomaly_prompts=("a photo of a scratched metal surface",),
)
```

Set `OvCoast(pretrained=False)` to run with small randomly-initialized stand-in backbones (no
checkpoint downloads; useful for CI and smoke tests).

</details>
