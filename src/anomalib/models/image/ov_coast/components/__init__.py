# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Components for the OV-COAST model.

This sub-package contains the building blocks of the OV-COAST training
strategy: the CAT-Seg-style coupling segmentation head, the pixel-balanced
log-sum-exp loss, and the CLIP backbone loaders.
"""

from .backbones import TinyTextEncoder, TinyVisualEncoder, load_backbones
from .coupling_head import CouplingBlock, CouplingSegmentationHead
from .pixel_balanced_lse import PixelBalancedLogSumExpLoss

__all__ = [
    "CouplingBlock",
    "CouplingSegmentationHead",
    "PixelBalancedLogSumExpLoss",
    "TinyTextEncoder",
    "TinyVisualEncoder",
    "load_backbones",
]
