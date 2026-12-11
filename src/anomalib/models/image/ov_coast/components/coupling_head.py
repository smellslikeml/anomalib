# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Coupling segmentation head for OV-COAST.

Implements the CAT-Seg-style "coupling" decoder used by OV-COAST: a stack of
transformer blocks in which the class (text) tokens of the target vocabulary
and the dense visual tokens of the image attend to each other. The per-pixel
class logits are computed as scaled cosine similarities between the refined
class tokens and the refined per-pixel features.

Only this head is trained by OV-COAST; the CLIP backbone is frozen so the
pre-trained latent space that open-vocabulary segmentation depends on is
preserved.

Reference:
    Reichard et al., "Robust Open Vocabulary Anomaly Segmentation Across Domain
    and Semantic Shifts", arXiv:2612.15289. https://arxiv.org/abs/2612.15289
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn


class CouplingBlock(nn.Module):
    """Single coupling block exchanging information between text and visual tokens.

    The block applies, in order: self-attention on the class tokens,
    cross-attention from class tokens to pixel tokens, cross-attention from
    pixel tokens to class tokens, and a feed-forward update of both token
    sets. All sub-layers are pre-norm residual updates.

    Args:
        hidden_dim: Token dimensionality. Defaults to ``256``.
        num_heads: Number of attention heads. Must divide ``hidden_dim``.
            Defaults to ``8``.

    Raises:
        ValueError: If ``num_heads`` does not divide ``hidden_dim``.
    """

    def __init__(self, hidden_dim: int = 256, num_heads: int = 8) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            msg = f"num_heads ({num_heads}) must divide hidden_dim ({hidden_dim})"
            raise ValueError(msg)
        self.norm_class = nn.LayerNorm(hidden_dim)
        self.norm_pixel = nn.LayerNorm(hidden_dim)
        self.class_self_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.class_to_pixel_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.pixel_to_class_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm_class_ff = nn.LayerNorm(hidden_dim)
        self.norm_pixel_ff = nn.LayerNorm(hidden_dim)
        self.class_ff = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.pixel_ff = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )

    def forward(self, class_tokens: torch.Tensor, pixel_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Update class and pixel tokens.

        Args:
            class_tokens: Vocabulary tokens of shape ``(B, K, D)``.
            pixel_tokens: Spatial tokens of shape ``(B, N, D)`` where
                ``N = H' * W'``.

        Returns:
            Tuple of updated ``(class_tokens, pixel_tokens)``, each with the
            same shape as its input.
        """
        normalized_class = self.norm_class(class_tokens)
        updated_class = (
            class_tokens
            + self.class_self_attn(
                normalized_class,
                normalized_class,
                normalized_class,
                need_weights=False,
            )[0]
        )
        updated_class = (
            updated_class
            + self.class_to_pixel_attn(
                self.norm_class(updated_class),
                self.norm_pixel(pixel_tokens),
                self.norm_pixel(pixel_tokens),
                need_weights=False,
            )[0]
        )
        updated_pixel = (
            pixel_tokens
            + self.pixel_to_class_attn(
                self.norm_pixel(pixel_tokens),
                self.norm_class(updated_class),
                self.norm_class(updated_class),
                need_weights=False,
            )[0]
        )
        updated_class = updated_class + self.class_ff(self.norm_class_ff(updated_class))
        updated_pixel = updated_pixel + self.pixel_ff(self.norm_pixel_ff(updated_pixel))
        return updated_class, updated_pixel


class CouplingSegmentationHead(nn.Module):
    """CAT-Seg-style coupling decoder producing per-pixel class logits.

    Dense visual features and text embeddings are projected into a shared
    hidden space, refined by a stack of :class:`CouplingBlock` layers, and
    combined into per-pixel class logits via scaled cosine similarity between
    class tokens and pixel features.

    Args:
        embed_dim: Dimensionality of the backbone feature/text embeddings.
            Defaults to ``512``.
        hidden_dim: Internal token dimensionality of the decoder. Defaults to
            ``256``.
        num_layers: Number of coupling blocks. Defaults to ``3``.
        num_heads: Number of attention heads per block. Defaults to ``8``.
        logit_scale: Initial value of the learnable logit scale applied to the
            cosine similarities. Defaults to ``10.0``.

    Example:
        >>> head = CouplingSegmentationHead(embed_dim=64, hidden_dim=64, num_heads=4)
        >>> visual = torch.randn(2, 64, 8, 8)
        >>> text = torch.randn(2, 3, 64)
        >>> logits = head(visual, text)
        >>> logits.shape
        torch.Size([2, 3, 8, 8])
    """

    def __init__(
        self,
        embed_dim: int = 512,
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_heads: int = 8,
        logit_scale: float = 10.0,
    ) -> None:
        super().__init__()
        self.class_proj = nn.Linear(embed_dim, hidden_dim)
        self.pixel_proj = nn.Linear(embed_dim, hidden_dim)
        self.blocks = nn.ModuleList(CouplingBlock(hidden_dim, num_heads) for _ in range(num_layers))
        self.class_out = nn.Linear(hidden_dim, hidden_dim)
        self.pixel_out = nn.Linear(hidden_dim, hidden_dim)
        self.logit_scale = nn.Parameter(torch.tensor(float(logit_scale)))

    def forward(self, visual_features: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        """Compute per-pixel class logits.

        Args:
            visual_features: Dense backbone features of shape
                ``(B, embed_dim, H', W')``.
            text_embeddings: Vocabulary text embeddings of shape
                ``(B, K, embed_dim)``, or ``(K, embed_dim)`` to broadcast
                across the batch.

        Returns:
            Per-pixel class logits of shape ``(B, K, H', W')``.
        """
        batch_size, _, feat_h, feat_w = visual_features.shape
        if text_embeddings.dim() == 2:
            text_embeddings = text_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        class_tokens = self.class_proj(text_embeddings)
        pixel_tokens = self.pixel_proj(visual_features.flatten(start_dim=2).transpose(1, 2))

        for block in self.blocks:
            class_tokens, pixel_tokens = block(class_tokens, pixel_tokens)

        class_embeddings = F.normalize(self.class_out(class_tokens), dim=-1)
        pixel_embeddings = F.normalize(self.pixel_out(pixel_tokens), dim=-1)
        logits = torch.einsum("bkc,bnc->bkn", class_embeddings, pixel_embeddings) * self.logit_scale.clamp(max=100.0)
        return logits.view(batch_size, -1, feat_h, feat_w)
