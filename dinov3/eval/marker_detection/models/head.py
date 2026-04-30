# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""CenterNet-style detection head for DINOv3 patch features.

Inputs are a list of ``n_last_blocks`` patch-feature maps shaped
``(B, C, H/16, W/16)``. The head concatenates them along the channel dim,
runs two 3x3 conv blocks, bilinearly upsamples to stride 8, and emits two
predictions:

* ``heatmap``: ``(B, 1, H/8, W/8)`` — pre-sigmoid logits for marker presence.
* ``offset``:  ``(B, 2, H/8, W/8)`` — pre-sigmoid logits for sub-cell (dx, dy).

Coordinate decoding (cell index ``(col, row)`` at stride 8):
    ``x = (col + sigmoid(offset[0, row, col])) * 8``
    ``y = (row + sigmoid(offset[1, row, col])) * 8``

The bias of the heatmap output is initialized so that ``sigmoid(b) ≈ 0.01``
to stabilize early training (the prior in CornerNet/RetinaNet).
"""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvGNGELU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 32) -> None:
        super().__init__()
        gn_groups = min(groups, out_ch)
        # Make sure GroupNorm groups divide channels.
        while out_ch % gn_groups != 0 and gn_groups > 1:
            gn_groups -= 1
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm = nn.GroupNorm(gn_groups, out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class MarkerCenterHead(nn.Module):
    """Heatmap + offset head over multi-layer DINOv3 patch features."""

    def __init__(
        self,
        in_channels_per_layer: int,
        n_last_blocks: int = 4,
        head_channels: int = 256,
        upsample_factor: int = 2,
        prior_prob: float = 0.01,
    ) -> None:
        super().__init__()
        in_channels = in_channels_per_layer * n_last_blocks
        self.upsample_factor = upsample_factor
        self.neck = nn.Sequential(
            _ConvGNGELU(in_channels, head_channels),
            _ConvGNGELU(head_channels, head_channels),
        )
        self.heatmap_conv = nn.Conv2d(head_channels, 1, kernel_size=1)
        self.offset_conv = nn.Conv2d(head_channels, 2, kernel_size=1)
        # Standard focal-loss prior on the heatmap bias.
        bias_init = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.heatmap_conv.bias, bias_init)
        nn.init.zeros_(self.offset_conv.bias)
        # Small init so early predictions stay near the prior.
        nn.init.normal_(self.heatmap_conv.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.offset_conv.weight, mean=0.0, std=0.01)

    def forward(self, features: List[torch.Tensor]) -> dict:
        # ``features`` is a list of (B, C, H, W) tensors from the last n blocks.
        target_size = features[0].shape[-2:]
        resized: List[torch.Tensor] = []
        for f in features:
            if f.shape[-2:] != target_size:
                f = F.interpolate(f, size=target_size, mode="bilinear", align_corners=False)
            resized.append(f)
        x = torch.cat(resized, dim=1)
        x = self.neck(x)
        if self.upsample_factor != 1:
            x = F.interpolate(
                x,
                scale_factor=self.upsample_factor,
                mode="bilinear",
                align_corners=False,
            )
        heatmap_logits = self.heatmap_conv(x)
        offset_logits = self.offset_conv(x)
        return {
            "heatmap_logits": heatmap_logits,
            "offset_logits": offset_logits,
        }
