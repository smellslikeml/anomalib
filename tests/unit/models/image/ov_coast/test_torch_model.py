# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the OV-COAST torch model.

All tests use the random-weight stand-in backbones (``pretrained=False``) so no
network downloads or GPU are required.
"""

import torch

from anomalib import LearningType
from anomalib.data import ImageBatch, InferenceBatch
from anomalib.models.components import AnomalibModule
from anomalib.models.image.ov_coast.lightning_model import OvCoast
from anomalib.models.image.ov_coast.torch_model import OvCoastModel

# Small square input divisible by the stand-in encoders' patch size (16).
IMAGE_SIZE = 64


class TestOvCoastModel:
    """Test the OV-COAST torch model."""

    @staticmethod
    def test_constructs_with_default_config() -> None:
        """Test that the model constructs from its config without downloads."""
        model = OvCoastModel(pretrained=False, image_size=IMAGE_SIZE)
        assert model.head.class_proj.in_features == model.text_encoder.embed_dim
        assert len(model.anomaly_prompts) > 0

    @staticmethod
    def test_forward_produces_inference_batch() -> None:
        """Test that an inference forward pass yields an InferenceBatch with the right shapes."""
        model = OvCoastModel(pretrained=False, image_size=IMAGE_SIZE).eval()
        images = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE)
        with torch.no_grad():
            result = model(images)
        assert isinstance(result, InferenceBatch)
        assert result.anomaly_map.shape == (2, 1, IMAGE_SIZE, IMAGE_SIZE)
        assert result.pred_score.shape == (2,)

    @staticmethod
    def test_training_forward_returns_loss() -> None:
        """Test that a training forward pass returns the scalar head loss."""
        model = OvCoastModel(pretrained=False, image_size=IMAGE_SIZE).train()
        images = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)
        loss = model(images)
        assert loss.ndim == 0
        assert torch.isfinite(loss)

    @staticmethod
    def test_vocabulary_switch_changes_outputs() -> None:
        """Test that swapping the inference-time vocabulary changes the anomaly map.

        This is the paper's central claim: because the CLIP latent space is
        preserved, retargeting the vocabulary segments a different anomaly
        concept without re-training.
        """
        torch.manual_seed(0)
        model = OvCoastModel(pretrained=False, image_size=IMAGE_SIZE).eval()
        images = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)

        with torch.no_grad():
            first = model(images)
            model.set_vocabulary(
                background_prompt="a photo of a plain background",
                anomaly_prompts=("a photo of a completely different anomaly concept",),
            )
            second = model(images)

        assert not torch.allclose(first.anomaly_map, second.anomaly_map)

    @staticmethod
    def test_head_isolated_from_backbone() -> None:
        """Test that only the segmentation head receives gradients (loss isolation).

        The frozen backbone must not be part of the training graph: this is
        what preserves the CLIP latent space.
        """
        model = OvCoastModel(pretrained=False, image_size=IMAGE_SIZE).train()
        loss = model(torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE))
        loss.backward()

        visual_grads = [p.grad for p in model.visual_encoder.parameters() if p.grad is not None]
        head_grads = [p.grad for p in model.head.parameters() if p.grad is not None]

        assert visual_grads == []
        assert head_grads != []

    @staticmethod
    def test_empty_anomaly_prompts_raises() -> None:
        """Test that an empty anomaly vocabulary is rejected."""
        try:
            OvCoastModel(pretrained=False, anomaly_prompts=())
        except ValueError:
            pass
        else:
            msg = "Expected ValueError for empty anomaly_prompts"
            raise AssertionError(msg)


class TestOvCoastLightningModel:
    """Test the OV-COAST Lightning module."""

    @staticmethod
    def test_is_an_anomalib_module() -> None:
        """Test integration with anomalib's module registry base class."""
        model = OvCoast(pretrained=False, image_size=IMAGE_SIZE)
        assert isinstance(model, AnomalibModule)
        assert model.learning_type == LearningType.ONE_CLASS
        assert model.trainer_arguments == {"num_sanity_val_steps": 0}

    @staticmethod
    def test_optimizer_is_isolated_to_head() -> None:
        """Test that the optimizer only contains segmentation head parameters."""
        model = OvCoast(pretrained=False, image_size=IMAGE_SIZE)
        optimizer = model.configure_optimizers()
        head_params = {id(p) for p in model.model.head.parameters()}
        assert all(id(p) in head_params for group in optimizer.param_groups for p in group["params"])

    @staticmethod
    def test_validation_step_updates_batch() -> None:
        """Test the validation step through anomalib's typed Batch."""
        model = OvCoast(pretrained=False, image_size=IMAGE_SIZE).eval()
        batch = ImageBatch(image=torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE))
        output = model.validation_step(batch)
        # Anomalib batches store the anomaly map at (B, H, W).
        assert output.anomaly_map.shape == (1, IMAGE_SIZE, IMAGE_SIZE)
        assert output.pred_score.shape == (1,)
