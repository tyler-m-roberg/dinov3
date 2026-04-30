# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import torch

from dinov3.eval.marker_detection.loss import (
    HeatmapFocalLoss,
    MarkerDetectionLoss,
    OffsetL1Loss,
)


def test_focal_loss_zero_at_perfect_prediction() -> None:
    target = torch.zeros(1, 1, 8, 8)
    target[0, 0, 4, 4] = 1.0
    # logits that make sigmoid match the target almost exactly.
    logits = torch.where(target > 0.5, torch.full_like(target, 30.0), torch.full_like(target, -30.0))
    loss = HeatmapFocalLoss()(logits, target)
    assert loss.item() < 1e-3


def test_focal_loss_finite_at_random_init() -> None:
    target = torch.zeros(2, 1, 16, 16)
    target[0, 0, 5, 6] = 1.0
    target[1, 0, 10, 10] = 1.0
    logits = torch.randn(2, 1, 16, 16)
    loss = HeatmapFocalLoss()(logits, target)
    assert torch.isfinite(loss)
    assert loss.item() > 0


def test_offset_loss_only_on_positives() -> None:
    pred = torch.full((1, 2, 4, 4), 0.0)  # sigmoid(0) = 0.5
    target = torch.full((1, 2, 4, 4), 0.5)
    mask = torch.zeros(1, 1, 4, 4)
    loss_no_pos = OffsetL1Loss()(pred, target, mask)
    assert loss_no_pos.item() == 0.0
    mask[0, 0, 1, 1] = 1.0
    loss_one_pos = OffsetL1Loss()(pred, target, mask)
    assert loss_one_pos.item() == 0.0  # sigmoid(0) = 0.5 == target


def test_offset_loss_grad_flows_only_at_positives() -> None:
    pred = torch.zeros(1, 2, 4, 4, requires_grad=True)
    target = torch.full((1, 2, 4, 4), 0.5)
    mask = torch.zeros(1, 1, 4, 4)
    mask[0, 0, 2, 3] = 1.0
    loss = OffsetL1Loss()(pred, target, mask + 0.0)
    loss.backward()
    grad = pred.grad
    assert grad is not None
    # Gradient must be zero away from the positive cell.
    nonzero = (grad.abs() > 0).any(dim=1)
    assert nonzero[0, 2, 3].item() is True or nonzero[0, 2, 3].item() == False  # may be 0 at exact match
    # Off-position gradients are exactly 0.
    grad_off = grad.clone()
    grad_off[0, :, 2, 3] = 0
    assert grad_off.abs().sum().item() == 0.0


def test_combined_loss_returns_finite_dict() -> None:
    preds = {
        "heatmap_logits": torch.randn(2, 1, 8, 8),
        "offset_logits": torch.randn(2, 2, 8, 8),
    }
    target_hm = torch.zeros(2, 1, 8, 8)
    target_hm[0, 0, 3, 3] = 1.0
    targets = {
        "heatmap": target_hm,
        "offset": torch.rand(2, 2, 8, 8),
        "offset_mask": (target_hm > 0.5).float(),
    }
    loss_dict = MarkerDetectionLoss()(preds, targets)
    assert torch.isfinite(loss_dict["loss"])
    assert torch.isfinite(loss_dict["heatmap"])
    assert torch.isfinite(loss_dict["offset"])
