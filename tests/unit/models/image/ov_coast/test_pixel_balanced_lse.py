# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the OV-COAST pixel-balanced log-sum-exp loss."""

import pytest
import torch

from anomalib.models.image.ov_coast.components.pixel_balanced_lse import PixelBalancedLogSumExpLoss


class TestPixelBalancedLogSumExpLoss:
    """Test the pixel-balanced log-sum-exp loss."""

    @staticmethod
    def test_returns_scalar() -> None:
        """Test that the loss reduces to a scalar."""
        logits = torch.randn(2, 3, 8, 8)
        targets = torch.zeros(2, 8, 8, dtype=torch.long)
        loss = PixelBalancedLogSumExpLoss()(logits, targets)
        assert loss.ndim == 0
        assert torch.isfinite(loss)

    @staticmethod
    def test_reduces_on_trivial_case() -> None:
        """Test that the loss decreases when the head learns a trivial mapping."""
        torch.manual_seed(0)
        logits = torch.nn.Parameter(torch.randn(1, 2, 4, 4))
        targets = torch.zeros(1, 4, 4, dtype=torch.long)
        loss_fn = PixelBalancedLogSumExpLoss()
        optimizer = torch.optim.SGD([logits], lr=1.0)

        first_loss = loss_fn(logits, targets).detach()
        for _ in range(20):
            optimizer.zero_grad()
            loss = loss_fn(logits, targets)
            loss.backward()
            optimizer.step()
        final_loss = loss.detach()

        assert final_loss < first_loss

    @staticmethod
    def test_pixel_balancing_upweights_rare_class() -> None:
        """Test that the rare anomalous pixel dominates the balanced loss.

        With one badly-classified anomalous pixel among many well-classified
        background pixels, the uniform pixel mean is tiny while the
        pixel-balanced loss is on the order of the anomalous pixel's own loss.
        """
        # One anomalous pixel (badly classified) among 63 correct background pixels.
        targets = torch.zeros(1, 8, 8, dtype=torch.long)
        targets[0, 0, 0] = 1
        # Class 0 (background) receives the high logit everywhere. This is
        # correct for the 63 background pixels (low loss) but wrong for the
        # single anomalous pixel, whose target class is 1 (high loss).
        logits = torch.zeros(1, 2, 8, 8) + torch.tensor([5.0, -5.0]).view(1, 2, 1, 1)

        balanced = PixelBalancedLogSumExpLoss()(logits, targets)
        per_pixel = torch.logsumexp(logits - logits.gather(1, targets.unsqueeze(1)), dim=1)
        uniform_mean = per_pixel.mean()

        # Background counts: 63 background pixels, 1 anomalous pixel, so the
        # anomalous pixel receives an inverse-frequency weight of 63 and
        # contributes 63 / 126 = 1/2 of the balanced loss.
        anomalous_loss = per_pixel[0, 0, 0]
        assert balanced > 0.4 * anomalous_loss
        assert uniform_mean < 0.2 * anomalous_loss

    @staticmethod
    def test_raises_on_incompatible_shapes() -> None:
        """Test that mismatched logits/target shapes raise a ValueError."""
        logits = torch.randn(2, 3, 8, 8)
        targets = torch.zeros(3, 8, 8, dtype=torch.long)
        with pytest.raises(ValueError, match="Incompatible shapes"):
            PixelBalancedLogSumExpLoss()(logits, targets)

    @staticmethod
    def test_raises_on_negative_positive_weight() -> None:
        """Test that a negative positive_weight raises a ValueError."""
        with pytest.raises(ValueError, match="non-negative"):
            PixelBalancedLogSumExpLoss(positive_weight=-1.0)
