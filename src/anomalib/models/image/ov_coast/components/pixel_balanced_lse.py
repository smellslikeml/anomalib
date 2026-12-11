# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pixel-balanced log-sum-exp (PB-LSE) segmentation loss for OV-COAST.

OV-COAST adapts an open-vocabulary segmentation model for anomaly segmentation
with a pixel-balanced log-sum-exp loss. For every pixel, the multiclass logistic
loss is expressed in log-sum-exp form over the class logits, and each pixel is
weighted by the inverse frequency of its ground-truth class so that heavily
imbalanced supervision (vast background/void regions with only a handful of
anomalous pixels) contributes a balanced gradient signal.

This loss is applied only to the segmentation head: the CLIP backbone is kept
frozen elsewhere in the model, so the CLIP latent space that open-vocabulary
segmentation relies on is preserved rather than overfit.

Reference:
    Reichard et al., "Robust Open Vocabulary Anomaly Segmentation Across Domain
    and Semantic Shifts", arXiv:2612.15289. https://arxiv.org/abs/2612.15289
"""

import torch
from torch import nn


class PixelBalancedLogSumExpLoss(nn.Module):
    """Pixel-balanced log-sum-exp loss for anomaly segmentation.

    For a pixel ``i`` with ground-truth class ``y_i`` and logits ``z_i``, the
    per-pixel loss is the log-sum-exp form of the multiclass logistic loss::

        l_i = logsumexp_c (z_ic - z_iy_i)

    Each pixel is weighted by the inverse frequency of its class within the
    batch (normalized to mean 1), which prevents the dominant background/void
    class from drowning out the rare anomalous pixels. The anomalous classes
    can additionally be up-weighted with ``positive_weight``.

    Args:
        background_index: Index of the background/void class in the vocabulary.
            Defaults to ``0``.
        positive_weight: Additional weight applied to all non-background
            (anomalous) pixels. Defaults to ``1.0``.
        eps: Small constant to avoid division by zero. Defaults to ``1e-6``.

    Example:
        >>> logits = torch.randn(2, 3, 8, 8)
        >>> targets = torch.zeros(2, 8, 8, dtype=torch.long)
        >>> loss = PixelBalancedLogSumExpLoss()(logits, targets)
        >>> loss.ndim
        0
    """

    def __init__(self, background_index: int = 0, positive_weight: float = 1.0, eps: float = 1e-6) -> None:
        super().__init__()
        if positive_weight < 0:
            msg = f"positive_weight must be non-negative, got {positive_weight}"
            raise ValueError(msg)
        self.background_index = background_index
        self.positive_weight = positive_weight
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute the pixel-balanced log-sum-exp loss.

        Args:
            logits: Per-pixel class logits of shape ``(B, num_classes, H, W)``.
            targets: Ground-truth class indices of shape ``(B, H, W)``.

        Returns:
            Scalar loss value.

        Raises:
            ValueError: If ``logits`` and ``targets`` shapes are inconsistent.
        """
        if logits.shape[0] != targets.shape[0] or logits.shape[-2:] != targets.shape[-2:]:
            msg = (
                f"Incompatible shapes for logits {tuple(logits.shape)} and targets {tuple(targets.shape)}. "
                f"Expected targets of shape (B, H, W) matching logits (B, num_classes, H, W)."
            )
            raise ValueError(msg)

        # Ground-truth logit per pixel: (B, 1, H, W)
        target_logits = logits.gather(1, targets.unsqueeze(1))
        # Per-pixel log-sum-exp logistic loss: (B, H, W)
        per_pixel_loss = torch.logsumexp(logits - target_logits, dim=1)

        # Pixel balancing: weight each pixel by the inverse frequency of its
        # class in the batch, normalized to mean 1. Anomalous pixels (all
        # non-background classes) receive an extra ``positive_weight`` factor.
        with torch.no_grad():
            counts = torch.bincount(targets.flatten(), minlength=logits.shape[1]).float()
            class_weights = 1.0 / counts.clamp_min(1.0)
            class_weights = class_weights / class_weights.sum().clamp_min(self.eps) * counts.sum()
            pixel_weights = class_weights[targets]
            is_positive = targets != self.background_index
            pixel_weights = torch.where(
                is_positive,
                pixel_weights * self.positive_weight,
                pixel_weights,
            )

        return (pixel_weights * per_pixel_loss).sum() / pixel_weights.sum().clamp_min(self.eps)
