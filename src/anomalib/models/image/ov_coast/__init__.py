# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""OV-COAST: Open-vocabulary anomaly segmentation across domain and semantic shifts.

OV-COAST adapts an open-vocabulary segmentation model (CAT-Seg/SAN family,
CLIP backbone) for anomaly segmentation via (1) a pixel-balanced log-sum-exp
loss isolated to the segmentation head and (2) training on unconstrained
background/void data, so the CLIP latent space is preserved rather than
overfit. At inference the target class vocabulary is swapped to segment
anomalies zero-shot in new domains.

Example:
    >>> from anomalib.models.image import OvCoast
    >>> model = OvCoast()

Reference:
    Reichard et al., "Robust Open Vocabulary Anomaly Segmentation Across Domain
    and Semantic Shifts", arXiv:2612.15289. https://arxiv.org/abs/2612.15289
"""

from .lightning_model import OvCoast

__all__ = ["OvCoast"]
