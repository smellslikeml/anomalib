# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Backbone encoders for OV-COAST.

OV-COAST adapts an open-vocabulary segmentation model built on a CLIP backbone.
Two backbone paths are provided:

- ``pretrained=True``: the pre-trained open-clip ``ViT-B-16`` checkpoint (the
  smallest CLIP checkpoint used by the CAT-Seg/SAN open-vocabulary segmentation
  family), downloaded on first use. Requires ``open-clip-torch``.
- ``pretrained=False``: small randomly-initialized stand-in encoders with the
  same interface, so the model can be constructed and run end-to-end in CI
  without downloading weights or requiring a GPU.

Both paths expose the same minimal interface used by :class:`~anomalib.models.image.ov_coast.torch_model.OvCoastModel`:

- ``visual_encoder(images: Tensor) -> Tensor`` mapping ``(B, 3, H, W)`` images
  to dense features of shape ``(B, embed_dim, H / patch, W / patch)``.
- ``text_encoder(prompts: list[str]) -> Tensor`` mapping a list of prompts to
  ``(K, embed_dim)`` embeddings.

Reference:
    Reichard et al., "Robust Open Vocabulary Anomaly Segmentation Across Domain
    and Semantic Shifts", arXiv:2612.15289. https://arxiv.org/abs/2612.15289
"""

import hashlib

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

# Smallest CLIP checkpoint used by the CAT-Seg/SAN open-vocabulary segmentation
# family. Kept small to honour the backoff constraint for resource-constrained
# environments.
DEFAULT_ENCODER_NAME = "ViT-B-16"
DEFAULT_PRETRAINED = "openai"

# Embedding dimension used by the randomly-initialized stand-in encoders.
STUB_EMBED_DIM = 64


class OpenClipVisualEncoder(nn.Module):
    """Adapter exposing an open-clip CLIP visual tower as a dense feature extractor.

    Runs the CLIP vision transformer and reshapes its patch tokens into a
    ``(B, embed_dim, H', W')`` feature map.

    Args:
        model: An ``open_clip`` model instance.
        patch_size: Patch size of the visual tower. Defaults to ``16``.
    """

    def __init__(self, model: nn.Module, patch_size: int = 16) -> None:
        super().__init__()
        self.model = model
        self.patch_size = patch_size
        self.model.visual.output_tokens = True
        self.embed_dim = self.model.visual.output_dim

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Extract dense visual features.

        Args:
            images: Input images of shape ``(B, 3, H, W)``.

        Returns:
            Dense features of shape ``(B, embed_dim, H // patch_size, W // patch_size)``.
        """
        _, patch_tokens = self.model.visual(images)
        feat_h = images.shape[-2] // self.patch_size
        feat_w = images.shape[-1] // self.patch_size
        return patch_tokens.reshape(patch_tokens.shape[0], feat_h, feat_w, -1).permute(0, 3, 1, 2)


class OpenClipTextEncoder(nn.Module):
    """Adapter exposing an open-clip CLIP text tower with a prompt-list interface.

    Args:
        model: An ``open_clip`` model instance.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.embed_dim = self.model.text_projection.shape[1]

    def forward(self, prompts: list[str]) -> torch.Tensor:
        """Encode a list of prompts.

        Args:
            prompts: Prompt strings of length ``K``.

        Returns:
            Text embeddings of shape ``(K, embed_dim)``, L2-normalized.
        """
        from open_clip.tokenizer import tokenize

        tokens = tokenize(prompts).to(self.model.device if hasattr(self.model, "device") else None)
        text_features = self.model.encode_text(tokens)
        return F.normalize(text_features, dim=-1)


class TinyVisualEncoder(nn.Module):
    """Small randomly-initialized stand-in for the CLIP visual tower.

    A stride-``patch_size`` convolution produces dense features with the same
    layout as :class:`OpenClipVisualEncoder`, allowing the full OV-COAST model
    to run on synthetic data in CI without downloading checkpoints.

    Args:
        embed_dim: Output feature dimensionality. Defaults to ``64``.
        patch_size: Spatial stride of the feature map. Defaults to ``16``.
        seed: Seed used to initialize the convolution deterministically.
            Defaults to ``42``.
    """

    def __init__(self, embed_dim: int = STUB_EMBED_DIM, patch_size: int = 16, seed: int = 42) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        torch.manual_seed(seed)
        for param in self.proj.parameters():
            param.data.normal_(0.0, 0.02)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Extract dense visual features.

        Args:
            images: Input images of shape ``(B, 3, H, W)``.

        Returns:
            Dense features of shape ``(B, embed_dim, H // patch_size, W // patch_size)``.
        """
        return self.proj(images)


class TinyTextEncoder(nn.Module):
    """Deterministic stand-in for the CLIP text tower.

    Each prompt is embedded via a hash-seeded Gaussian vector, so different
    prompts deterministically produce different embeddings. This makes
    inference-time vocabulary switching observable without any pre-trained
    weights, which is the property OV-COAST relies on for zero-shot transfer.

    Args:
        embed_dim: Output embedding dimensionality. Defaults to ``64``.
    """

    def __init__(self, embed_dim: int = STUB_EMBED_DIM) -> None:
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, prompts: list[str]) -> torch.Tensor:
        """Embed a list of prompts deterministically.

        Args:
            prompts: Prompt strings of length ``K``.

        Returns:
            L2-normalized text embeddings of shape ``(K, embed_dim)``.
        """
        embeddings = []
        for prompt in prompts:
            seed = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16)
            generator = torch.Generator().manual_seed(seed)
            embeddings.append(torch.randn(self.embed_dim, generator=generator))
        return F.normalize(torch.stack(embeddings), dim=-1)


def load_backbones(encoder_name: str = DEFAULT_ENCODER_NAME, pretrained: bool = True) -> tuple[nn.Module, nn.Module]:
    """Load the visual and text encoders used by OV-COAST.

    Args:
        encoder_name: CLIP model name (used only when ``pretrained=True``).
            Defaults to ``"ViT-B-16"``.
        pretrained: If ``True``, load the pre-trained open-clip checkpoint
            (downloads weights on first use). If ``False``, return small
            randomly-initialized stand-in encoders suitable for CI. Defaults
            to ``True``.

    Returns:
        Tuple of ``(visual_encoder, text_encoder)``.

    Raises:
        ImportError: If ``pretrained=True`` but ``open_clip`` is not installed.
    """
    if not pretrained:
        return TinyVisualEncoder(), TinyTextEncoder()

    try:
        import open_clip
    except ImportError as exception:
        msg = (
            "open_clip is required for the pre-trained OV-COAST backbones. Install it with: "
            "'pip install anomalib[clip]' or use pretrained=False for the random-weight CI path."
        )
        raise ImportError(msg) from exception

    model, _, _ = open_clip.create_model_and_transforms(encoder_name, pretrained=DEFAULT_PRETRAINED)
    return OpenClipVisualEncoder(model), OpenClipTextEncoder(model)
