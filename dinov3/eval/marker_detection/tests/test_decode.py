# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import torch

from dinov3.eval.marker_detection.decode import decode_heatmap, heatmap_nms


def test_nms_keeps_only_local_maxima() -> None:
    scores = torch.zeros(1, 1, 5, 5)
    scores[0, 0, 2, 2] = 0.9
    scores[0, 0, 1, 2] = 0.5
    scores[0, 0, 4, 4] = 0.7
    out = heatmap_nms(scores, kernel=3)
    assert out[0, 0, 2, 2] == 0.9
    assert out[0, 0, 1, 2] == 0.0
    assert out[0, 0, 4, 4] == 0.7


def test_decode_recovers_subcell_coordinate() -> None:
    # Build a one-cell heatmap with a known center.
    H, W = 8, 8
    stride = 8
    target_x, target_y = 19.0, 35.0  # in image pixels
    col, row = int(target_x // stride), int(target_y // stride)
    dx = target_x / stride - col
    dy = target_y / stride - row
    # Logits chosen so sigmoid is ~1 at the peak.
    hm = torch.full((1, 1, H, W), -10.0)
    hm[0, 0, row, col] = 10.0
    off = torch.full((1, 2, H, W), 0.0)

    def _logit(p: float) -> float:
        return float(torch.logit(torch.tensor(p, dtype=torch.float64)).item())

    off[0, 0, row, col] = _logit(dx)
    off[0, 1, row, col] = _logit(dy)
    dets = decode_heatmap(hm, off, output_stride=stride, score_threshold=0.5, top_k=1)
    assert dets[0].shape == (1, 3)
    x, y, s = dets[0][0].tolist()
    assert abs(x - target_x) < 1e-3
    assert abs(y - target_y) < 1e-3
    assert s > 0.99
