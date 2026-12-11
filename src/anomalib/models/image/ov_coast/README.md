# OV-COAST: Open-Vocabulary Anomaly Segmentation Across Domain and Semantic Shifts

This is a from-paper implementation of the [OV-COAST](https://arxiv.org/abs/2612.15289) training strategy.
No reference implementation is published; this port follows the paper's description of the mechanism,
and details the paper leaves unstated are approximated.

Model Type: Segmentation

## Description

OV-COAST adapts an open-vocabulary segmentation model (CAT-Seg/SAN family, CLIP backbone) for anomaly
segmentation. The adaptation is a *training strategy*, not an architectural change:

- A **pixel-balanced log-sum-exp (PB-LSE) loss** is applied only to the segmentation head. The CLIP
  backbone is frozen during adaptation, so the pre-trained CLIP latent space that open-vocabulary
  segmentation relies on is preserved rather than overfit.
- The head is trained on **unconstrained background/void data**: every training pixel is treated as
  background, so no anomaly annotations are needed.

At inference, the target class vocabulary is swapped — the text prompts describing the anomaly classes
are replaced per domain — and the model segments anomalies zero-shot in the new domain. Because the
CLIP space was preserved during training, this switch does not require re-training.

## How it differs from WinCLIP and VLM-AD

anomalib already ships zero-shot/VLM models. OV-COAST is distinct from both:

- **WinCLIP** is a training-free, window-based use of a frozen CLIP model for anomaly classification
  and segmentation. OV-COAST *adapts* an open-vocabulary segmentation model with a head-isolated loss
  over void/background data; the contribution is the training strategy and its cross-domain
  zero-shot transfer claim, not CLIP usage itself.
- **VLM-AD** queries a vision-language model with prompts at inference time. OV-COAST trains a
  dedicated segmentation head that consumes CLIP text embeddings of the (swappable) target vocabulary.

If asked "why not WinCLIP": the answer is the training strategy and the domain-transfer claim.

## Usage

OV-COAST trains its head on normal (background) images:

```shell
anomalib train --model OvCoast --data MVTecAD
```

For a CI-friendly run without downloading checkpoints, use the random-weight stand-in backbones:

```python
from anomalib.models.image import OvCoast

model = OvCoast(pretrained=False)
```

The inference-time vocabulary can be swapped to retarget the segmentation:

```python
model.model.set_vocabulary(
    background_prompt="a photo of a plain background",
    anomaly_prompts=("a photo of a scratched metal surface",),
)
```

## Parameters

| Parameter          | Type       | Description                                                                                     | Default             |
| :----------------- | :--------- | :---------------------------------------------------------------------------------------------- | :------------------ |
| encoder_name       | str        | CLIP model name used when `pretrained=True`.                                                    | `"ViT-B-16"`        |
| pretrained         | bool       | Use the pre-trained CLIP checkpoint. `False` uses random-weight stand-ins (no downloads).        | `True`              |
| image_size         | int        | Input image size.                                                                               | `240`               |
| hidden_dim         | int        | Internal dimensionality of the coupling head.                                                   | `256`               |
| num_coupling_layers| int        | Number of coupling blocks in the segmentation head.                                             | `3`                 |
| num_heads          | int        | Attention heads per coupling block.                                                             | `8`                 |
| background_prompt  | str        | Text prompt for the background/void class.                                                      | OV-COAST default    |
| anomaly_prompts    | list[str]  | Text prompts for the anomaly classes; swap at inference to retarget the segmentation.           | OV-COAST defaults   |
| positive_weight    | float      | Extra loss weight for anomalous pixels during supervised adaptation.                            | `1.0`               |
| lr                 | float      | Learning rate for the segmentation head.                                                        | `1e-4`              |
| weight_decay       | float      | Weight decay for AdamW.                                                                         | `1e-4`              |

## Benchmark

Coming soon...

<!-- All results gathered with seed `42`. -->
