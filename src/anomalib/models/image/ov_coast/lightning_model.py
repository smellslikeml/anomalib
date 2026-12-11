# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""OV-COAST: Open-Vocabulary COast-Anomaly Segmentation Training strategy.

OV-COAST adapts an open-vocabulary segmentation model (CAT-Seg/SAN family,
CLIP backbone) for anomaly segmentation. The adaptation follows two principles
described in the paper:

1. The pixel-balanced log-sum-exp (PB-LSE) loss is applied only to the
   segmentation head. The CLIP backbone stays frozen so the pre-trained latent
   space that open-vocabulary segmentation relies on is preserved rather than
   overfit.
2. The head is trained on unconstrained background/void data: every training
   pixel is treated as background, so no anomaly annotations are required for
   the adaptation. In anomalib this maps to a standard one-class training run
   over normal images.

At inference the target class vocabulary is swapped (``anomaly_prompts``), so
anomalies are segmented zero-shot in new domains.

Note:
    This is a from-paper port: no reference implementation is published. The
    mechanism follows the paper's description of the training strategy; where
    the paper leaves details unstated (decoder size, prompts, input
    resolution), this implementation approximates them and flags the fidelity
    caveat.

Example:
    >>> from anomalib.data import MVTecAD
    >>> from anomalib.models import OvCoast
    >>> from anomalib.engine import Engine

    >>> datamodule = MVTecAD()
    >>> model = OvCoast()
    >>> engine = Engine()

    >>> engine.fit(model, datamodule=datamodule)  # doctest: +SKIP
    >>> predictions = engine.predict(model, datamodule=datamodule)  # doctest: +SKIP

Reference:
    Reichard et al., "Robust Open Vocabulary Anomaly Segmentation Across Domain
    and Semantic Shifts", arXiv:2612.15289. https://arxiv.org/abs/2612.15289

See Also:
    :class:`anomalib.models.image.ov_coast.torch_model.OvCoastModel`:
        PyTorch implementation of the OV-COAST model.
"""

import logging
from typing import Any

import torch
from lightning.pytorch.utilities.types import STEP_OUTPUT, OptimizerLRScheduler
from torchvision.transforms.v2 import Compose, InterpolationMode, Normalize, Resize

from anomalib import LearningType
from anomalib.data import Batch
from anomalib.metrics import Evaluator
from anomalib.models.components import AnomalibModule
from anomalib.models.image.ov_coast.torch_model import (
    DEFAULT_ANOMALY_PROMPTS,
    DEFAULT_BACKGROUND_PROMPT,
    DEFAULT_IMAGE_SIZE,
    OvCoastModel,
)
from anomalib.post_processing import PostProcessor
from anomalib.pre_processing import PreProcessor
from anomalib.visualization import Visualizer

logger = logging.getLogger(__name__)

# Training defaults: the segmentation head is small, so a conservative
# optimizer keeps the adaptation from drifting away from the CLIP space.
TRAINING_DEFAULTS: dict[str, Any] = {
    "lr": 1e-4,
    "weight_decay": 1e-4,
}

# CLIP normalization statistics used by the open-clip checkpoints.
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class OvCoast(AnomalibModule):
    """OV-COAST Lightning Module.

    Adapts the segmentation head of a CLIP-backed open-vocabulary segmentation
    model for anomaly segmentation using the pixel-balanced log-sum-exp loss on
    background/void data. Only head parameters are learned; the CLIP backbone
    is frozen.

    Args:
        encoder_name: CLIP model name. Defaults to ``"ViT-B-16"``.
        pretrained: Load the pre-trained CLIP checkpoint. Set to ``False`` to
            use small randomly-initialized stand-in encoders (CI-friendly,
            no downloads). Defaults to ``True``.
        image_size: Input image size. Defaults to ``240``.
        hidden_dim: Internal dimensionality of the coupling head. Defaults to
            ``256``.
        num_coupling_layers: Number of coupling blocks in the head. Defaults to
            ``3``.
        num_heads: Attention heads per coupling block. Defaults to ``8``.
        background_prompt: Text prompt for the background/void class. Defaults
            to the OV-COAST default.
        anomaly_prompts: Text prompts for the anomaly classes. Swapping these
            at inference time retargets the segmentation zero-shot. Defaults to
            the OV-COAST default prompts.
        positive_weight: Extra loss weight for anomalous pixels during
            supervised adaptation. Defaults to ``1.0``.
        lr: Learning rate for the head. Defaults to ``1e-4``.
        weight_decay: Weight decay for AdamW. Defaults to ``1e-4``.
        pre_processor: Pre-processor configuration.
        post_processor: Post-processor configuration.
        evaluator: Evaluator configuration.
        visualizer: Visualizer configuration.

    Example:
        >>> from anomalib.data import MVTecAD
        >>> from anomalib.models.image import OvCoast
        >>> from anomalib.engine import Engine

        >>> model = OvCoast()
        >>> datamodule = MVTecAD()
        >>> engine = Engine()
        >>> engine.fit(model, datamodule=datamodule)  # doctest: +SKIP
    """

    def __init__(
        self,
        encoder_name: str = "ViT-B-16",
        pretrained: bool = True,
        image_size: int = DEFAULT_IMAGE_SIZE,
        hidden_dim: int = 256,
        num_coupling_layers: int = 3,
        num_heads: int = 8,
        background_prompt: str = DEFAULT_BACKGROUND_PROMPT,
        anomaly_prompts: list[str] | None = None,
        positive_weight: float = 1.0,
        lr: float = TRAINING_DEFAULTS["lr"],
        weight_decay: float = TRAINING_DEFAULTS["weight_decay"],
        pre_processor: PreProcessor | bool = True,
        post_processor: PostProcessor | bool = True,
        evaluator: Evaluator | bool = True,
        visualizer: Visualizer | bool = True,
    ) -> None:
        if anomaly_prompts is None:
            anomaly_prompts = list(DEFAULT_ANOMALY_PROMPTS)
        if len(anomaly_prompts) == 0:
            msg = "anomaly_prompts must contain at least one prompt"
            raise ValueError(msg)

        if pre_processor is True:
            pre_processor = self.configure_pre_processor(image_size=(image_size, image_size))

        super().__init__(
            pre_processor=pre_processor,
            post_processor=post_processor,
            evaluator=evaluator,
            visualizer=visualizer,
        )

        self.model = OvCoastModel(
            encoder_name=encoder_name,
            pretrained=pretrained,
            image_size=image_size,
            hidden_dim=hidden_dim,
            num_coupling_layers=num_coupling_layers,
            num_heads=num_heads,
            background_prompt=background_prompt,
            anomaly_prompts=tuple(anomaly_prompts),
            positive_weight=positive_weight,
        )

        self.lr = lr
        self.weight_decay = weight_decay

    @classmethod
    def configure_pre_processor(cls, image_size: tuple[int, int] | None = None) -> PreProcessor:
        """Configure default preprocessing for OV-COAST.

        Uses CLIP normalization matching the frozen CLIP backbone's training
        distribution. Default image size is 240, matching the resolution used
        by the ViT-B/16 CLIP checkpoints.

        Args:
            image_size: Target size as (H, W). Defaults to (240, 240).

        Returns:
            Configured PreProcessor.
        """
        image_size = image_size or (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)

        data_transforms = Compose([
            Resize(image_size, antialias=True, interpolation=InterpolationMode.BICUBIC),
            Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ])

        return PreProcessor(transform=data_transforms)

    def training_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        """Training step: adapt the head on background/void data.

        Every pixel of the training images is treated as background, following
        the paper's unconstrained-background training regime; no anomaly
        annotations are used.

        Args:
            batch: Input batch with images.
            *args: Unused.
            **kwargs: Unused.

        Returns:
            Dict with computed loss.
        """
        del args, kwargs
        loss = self.model(batch.image)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return {"loss": loss}

    def validation_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        """Validation step: compute anomaly scores and maps.

        Args:
            batch: Input batch with images.
            *args: Unused.
            **kwargs: Unused.

        Returns:
            Updated batch with predictions.
        """
        del args, kwargs
        predictions = self.model(batch.image)
        return batch.update(pred_score=predictions.pred_score, anomaly_map=predictions.anomaly_map)

    def configure_optimizers(self) -> OptimizerLRScheduler:
        """Configure AdamW for the segmentation head parameters only.

        The loss is isolated to the segmentation head: the frozen CLIP backbone
        receives no updates, preserving the CLIP latent space.

        Returns:
            Optimizer configuration.
        """
        return torch.optim.AdamW(
            self.model.head.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

    @property
    def learning_type(self) -> LearningType:
        """Return the learning type.

        The head is adapted on normal (background) samples only, making
        OV-COAST ONE_CLASS in Anomalib's taxonomy, even though inference is
        zero-shot with respect to the target vocabulary.

        Returns:
            LearningType.ONE_CLASS.
        """
        return LearningType.ONE_CLASS

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        """Return OV-COAST-specific trainer arguments.

        Returns:
            Trainer configuration dict.
        """
        return {"num_sanity_val_steps": 0}
