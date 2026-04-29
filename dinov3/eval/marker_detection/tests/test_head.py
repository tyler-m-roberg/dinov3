# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import torch

from dinov3.eval.marker_detection.models.head import MarkerCenterHead


def test_head_output_shapes() -> None:
    head = MarkerCenterHead(in_channels_per_layer=64, n_last_blocks=2, head_channels=32, upsample_factor=2)
    feats = [torch.randn(2, 64, 8, 8) for _ in range(2)]
    out = head(feats)
    # Stride 16 -> stride 8 doubles the spatial dims.
    assert out["heatmap_logits"].shape == (2, 1, 16, 16)
    assert out["offset_logits"].shape == (2, 2, 16, 16)


def test_head_handles_mismatched_layer_sizes() -> None:
    head = MarkerCenterHead(in_channels_per_layer=64, n_last_blocks=2, head_channels=32, upsample_factor=1)
    feats = [torch.randn(1, 64, 8, 8), torch.randn(1, 64, 4, 4)]
    out = head(feats)
    # The smaller feature map is upsampled to match the first; output stays at 8x8.
    assert out["heatmap_logits"].shape == (1, 1, 8, 8)
