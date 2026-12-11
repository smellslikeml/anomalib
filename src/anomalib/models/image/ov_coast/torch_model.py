# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch model for the OV-COAST implementation.

OV-COAST adapts an open-vocabulary segmentation model (CAT-Seg/SAN family,
CLIP backbone) for anomaly segmentation via two changes to the training
strategy, with no change to the underlying architecture:

1. A pixel-balanced log-sum-exp (PB-LSE) loss that is applied only to the
   segmentation head — the CLIP backbone is frozen, so the pre-trained CLIP
   latent space is preserved rather than overfit.
2. Training on unconstrained background/void data: every training pixel is
   treated as background, so no anomaly annotations are needed for the
   adaptation.

At inference the target class vocabulary is swapped, which segments anomalies
zero-shot in new domains.

Note:
    This is a from-paper port: no reference implementation is published. The
    mechanism follows the paper's description of the training strategy and the
    CAT-Seg-style coupling decoder, but hyperparameters and architectural
    details not stated in the paper are approximated.

Reference:
    Reichard et al., "Robust Open Vocabulary Anomaly Segmentation Across Domain
    and Semantic Shifts", arXiv:2612.15289. https://arxiv.org/abs/2612.15289

See Also:
    :class:`anomalib.models.image.ov_coast.lightning_model.OvCoast`:
        OV-COAST Lightning model.
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from anomalib.data import InferenceBatch
from anomalib.models.components import GaussianBlur2d
from anomalib.models.image.ov_coast.components.backbones import (
    DEFAULT_ENCODER_NAME,
    load_backbones,
)
from anomalib.models.image.ov_coast.components.coupling_head import CouplingSegmentationHead
from anomalib.models.image.ov_coast.components.pixel_balanced_lse import PixelBalancedLogSumExpLoss

# Inference constants
DEFAULT_GAUSSIAN_KERNEL_SIZE = 5
DEFAULT_GAUSSIAN_SIGMA = 4.0
DEFAULT_IMAGE_SIZE = 240

# Default vocabulary. Index 0 is the background/void class the head is adapted
# on; the remaining prompts are the anomaly classes that light up at inference
# and can be swapped per domain at inference time.
DEFAULT_BACKGROUND_PROMPT = "a photo of a plain background with no object of interest"
DEFAULT_ANOMALY_PROMPTS: tuple[str, ...] = (
    "a photo of a damaged object",
    "a photo of a defective region",
    "a photo of an anomalous texture",
)


class OvCoastModel(nn.Module):
    """OV-COAST open-vocabulary anomaly segmentation model.

    A frozen CLIP backbone (visual + text towers) feeds a CAT-Seg-style
    coupling segmentation head. Training applies the pixel-balanced log-sum-exp
    loss to the head only, with all pixels treated as background (void data),
    preserving the CLIP latent space. At inference the anomaly map is derived
    from the non-background class channels of the head, so swapping the
    vocabulary switches the segmentation target.

    Args:
        encoder_name: CLIP model name used when ``pretrained=True``. Defaults
            to ``"ViT-B-16"``.
        pretrained: Use the pre-trained CLIP checkpoint. When ``False``, small
            randomly-initialized stand-in encoders are used so the model runs
            in CI without downloads. Defaults to ``True``.
        image_size: Input image size. Defaults to ``240``.
        hidden_dim: Internal dimensionality of the coupling head. Defaults to
            ``256``.
        num_coupling_layers: Number of coupling blocks in the head. Defaults to
            ``3``.
        num_heads: Attention heads per coupling block. Defaults to ``8``.
        background_prompt: Text prompt for the background/void class. Defaults
            to :data:`DEFAULT_BACKGROUND_PROMPT`.
        anomaly_prompts: Text prompts for the anomaly classes. Defaults to
            :data:`DEFAULT_ANOMALY_PROMPTS`.
        positive_weight: Extra loss weight for anomalous pixels. Defaults to
            ``1.0``.

    Raises:
        ValueError: If ``anomaly_prompts`` is empty.

    Example:
        >>> model = OvCoastModel(pretrained=False, image_size=64)
        >>> images = torch.randn(2, 3, 64, 64)
        >>> model.eval()
        OvCoastModel(...)
        >>> result = model(images)
        >>> result.anomaly_map.shape
        torch.Size([2, 1, 64, 64])
    """

    def __init__(
        self,
        encoder_name: str = DEFAULT_ENCODER_NAME,
        pretrained: bool = True,
        image_size: int = DEFAULT_IMAGE_SIZE,
        hidden_dim: int = 256,
        num_coupling_layers: int = 3,
        num_heads: int = 8,
        background_prompt: str = DEFAULT_BACKGROUND_PROMPT,
        anomaly_prompts: tuple[str, ...] = DEFAULT_ANOMALY_PROMPTS,
        positive_weight: float = 1.0,
    ) -> None:
        super().__init__()

        if len(anomaly_prompts) == 0:
            msg = "anomaly_prompts must contain at least one prompt"
            raise ValueError(msg)

        self.image_size = image_size
        self.background_prompt = background_prompt
        self.anomaly_prompts = tuple(anomaly_prompts)

        self.visual_encoder, self.text_encoder = load_backbones(encoder_name, pretrained)
        for param in self.visual_encoder.parameters():
            param.requires_grad = False
        for param in self.text_encoder.parameters():
            param.requires_grad = False

        self.head = CouplingSegmentationHead(
            embed_dim=self.text_encoder.embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_coupling_layers,
            num_heads=num_heads,
        )
        self.loss = PixelBalancedLogSumExpLoss(positive_weight=positive_weight)
        self.gaussian_blur = GaussianBlur2d(
            sigma=DEFAULT_GAUSSIAN_SIGMA,
            channels=1,
            kernel_size=DEFAULT_GAUSSIAN_KERNEL_SIZE,
        )

        # Vocabulary text embeddings (K, embed_dim). Not part of the saved
        # state: the vocabulary is re-encoded from the prompts on load.
        self.register_buffer("text_embeddings", torch.empty(0), persistent=False)
        self.set_vocabulary(background_prompt=self.background_prompt, anomaly_prompts=self.anomaly_prompts)

    @property
    def vocabulary(self) -> list[str]:
        """Return the current prompt vocabulary (background prompt first)."""
        return [self.background_prompt, *self.anomaly_prompts]

    def set_vocabulary(self, background_prompt: str, anomaly_prompts: tuple[str, ...]) -> None:
        """Encode a new vocabulary and cache its text embeddings.

        This is the inference-time vocabulary switch: because the backbone is
        frozen, swapping the prompts retargets the segmentation without any
        re-training.

        Args:
            background_prompt: Text prompt for the background/void class.
            anomaly_prompts: Text prompts for the anomaly classes.

        Raises:
            ValueError: If ``anomaly_prompts`` is empty.
        """
        if len(anomaly_prompts) == 0:
            msg = "anomaly_prompts must contain at least one prompt"
            raise ValueError(msg)
        self.background_prompt = background_prompt
        self.anomaly_prompts = tuple(anomaly_prompts)
        with torch.no_grad():
            self.text_embeddings = self.text_encoder(self.vocabulary).to(self.head.class_proj.weight.device)

    # Alias matching the paper's terminology for the inference-time switch.
    switch_vocabulary = set_vocabulary

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Extract frozen dense visual features.

        The backbone stays in eval mode and under ``no_grad`` even during
        training, so gradients are isolated to the segmentation head and the
        CLIP latent space is preserved.

        Args:
            images: Input images of shape ``(B, 3, H, W)``.

        Returns:
            Dense features of shape ``(B, embed_dim, H', W')``.
        """
        self.visual_encoder.eval()
        with torch.no_grad():
            return self.visual_encoder(images)

    def forward(
        self,
        images: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> torch.Tensor | InferenceBatch:
        """Forward pass.

        During training:
            Computes the pixel-balanced log-sum-exp loss of the head against
            per-pixel class targets. When ``targets`` is ``None`` (the paper's
            void/background regime), every pixel is treated as background.

        During inference:
            Computes per-pixel anomaly scores from the non-background class
            channels, upsamples them to the input resolution, and smooths them
            with a Gaussian kernel.

        Args:
            images: Input images of shape ``(B, 3, H, W)``.
            targets: Optional ground-truth class indices of shape ``(B, H, W)``.
                Only used in training mode; ``None`` means all-background
                (void) targets at the head's feature resolution.

        Returns:
            Training: loss as a scalar tensor.
            Inference: ``InferenceBatch`` with ``pred_score`` and ``anomaly_map``.
        """
        features = self.extract_features(images)
        logits = self.head(features, self.text_embeddings)

        if self.training:
            return self._training_forward(logits, targets)
        return self._inference_forward(logits, images)

    def _training_forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute the head-isolated PB-LSE training loss.

        Args:
            logits: Head logits of shape ``(B, K, H', W')``.
            targets: Ground-truth class indices of shape ``(B, H, W)``, or
                ``None`` for all-background (void) targets at the head's
                feature resolution.

        Returns:
            Loss as a scalar tensor.
        """
        if targets is None:
            # Unconstrained background/void data: every pixel is background.
            targets = torch.zeros(
                logits.shape[0],
                logits.shape[-2],
                logits.shape[-1],
                dtype=torch.long,
                device=logits.device,
            )
        elif targets.shape[-2:] != logits.shape[-2:]:
            # Targets are at image resolution; bring the head logits to match.
            logits = F.interpolate(logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)
        return self.loss(logits, targets)

    def _inference_forward(self, logits: torch.Tensor, images: torch.Tensor) -> InferenceBatch:
        """Compute anomaly scores and maps for inference.

        Args:
            logits: Head logits of shape ``(B, K, H', W')``.
            images: Original images for determining output size ``(B, 3, H, W)``.

        Returns:
            ``InferenceBatch`` with ``pred_score`` and ``anomaly_map``.
        """
        # Per-pixel anomaly probability: max sigmoid logit over the
        # non-background (anomaly) classes of the vocabulary.
        anomaly_probs = torch.sigmoid(logits[:, 1:])  # (B, K - 1, H', W')
        anomaly_map = anomaly_probs.amax(dim=1, keepdim=True)
        anomaly_map = F.interpolate(
            anomaly_map,
            size=(images.shape[-2], images.shape[-1]),
            mode="bilinear",
            align_corners=False,
        )
        anomaly_map = self.gaussian_blur(anomaly_map)

        pred_score = anomaly_map.amax(dim=(2, 3)).squeeze(1)
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)
