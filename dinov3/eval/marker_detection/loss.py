# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Losses for CenterNet-style marker detection.

* :class:`HeatmapFocalLoss` — penalty-reduced focal loss on a Gaussian-blurred
  heatmap target (CornerNet/CenterNet form). Positive locations are those with
  target == 1; non-positive locations are weighted by ``(1 - target)**beta`` so
  cells near a peak are penalized less.
* :class:`OffsetL1Loss` — L1 loss on the (dx, dy) prediction, applied only at
  positive cells (those with ``offset_mask == 1``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HeatmapFocalLoss(nn.Module):
    def __init__(self, alpha: float = 2.0, beta: float = 4.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: (B, 1, H, W)  target: (B, 1, H, W) in [0, 1]
        prob = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
        pos_mask = target.eq(1.0).float()
        neg_mask = 1.0 - pos_mask
        pos_loss = -((1 - prob) ** self.alpha) * torch.log(prob) * pos_mask
        neg_loss = (
            -((1 - target) ** self.beta)
            * (prob ** self.alpha)
            * torch.log(1 - prob)
            * neg_mask
        )
        n_pos = pos_mask.sum().clamp(min=1.0)
        return (pos_loss.sum() + neg_loss.sum()) / n_pos


class OffsetL1Loss(nn.Module):
    """L1 between sigmoid(offset_logits) and offset target, masked to positives."""

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # logits, target: (B, 2, H, W)   mask: (B, 1, H, W) in {0, 1}
        pred = torch.sigmoid(logits)
        loss = F.l1_loss(pred, target, reduction="none")
        # Broadcast mask across the 2 offset channels.
        loss = loss * mask
        n = mask.sum().clamp(min=1.0)
        return loss.sum() / (2.0 * n)


class MarkerDetectionLoss(nn.Module):
    def __init__(
        self,
        focal_alpha: float = 2.0,
        focal_beta: float = 4.0,
        offset_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.heatmap_loss = HeatmapFocalLoss(alpha=focal_alpha, beta=focal_beta)
        self.offset_loss = OffsetL1Loss()
        self.offset_weight = offset_weight

    def forward(self, preds: dict, targets: dict) -> dict:
        l_hm = self.heatmap_loss(preds["heatmap_logits"], targets["heatmap"])
        l_off = self.offset_loss(
            preds["offset_logits"], targets["offset"], targets["offset_mask"]
        )
        total = l_hm + self.offset_weight * l_off
        return {"loss": total, "heatmap": l_hm.detach(), "offset": l_off.detach()}
