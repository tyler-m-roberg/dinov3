# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Pure-tensor decoders that turn heatmap + offset predictions into points."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F


def heatmap_nms(scores: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    """Keep only local maxima within a kxk neighborhood.

    Args:
        scores: ``(B, 1, H, W)`` heatmap probabilities.
        kernel: NMS kernel size; must be odd.
    Returns:
        ``(B, 1, H, W)`` tensor where non-peak cells are zeroed out.
    """
    if kernel % 2 == 0:
        kernel += 1
    pad = kernel // 2
    pooled = F.max_pool2d(scores, kernel_size=kernel, stride=1, padding=pad)
    keep = (pooled == scores).float()
    return scores * keep


def decode_heatmap(
    heatmap_logits: torch.Tensor,
    offset_logits: torch.Tensor,
    output_stride: int,
    score_threshold: float = 0.3,
    top_k: int = 500,
    nms_kernel: int = 3,
) -> List[torch.Tensor]:
    """Decode a batch of predictions into per-image (N, 3) tensors of (x, y, score)."""
    scores = torch.sigmoid(heatmap_logits)
    offsets = torch.sigmoid(offset_logits)
    scores = heatmap_nms(scores, kernel=nms_kernel)
    B, _, H, W = scores.shape
    # Top-K per image.
    flat = scores.view(B, -1)
    k = min(top_k, flat.shape[1])
    topk_scores, topk_idx = flat.topk(k, dim=1)
    rows = (topk_idx // W).long()
    cols = (topk_idx % W).long()
    # Gather offsets at peak locations.
    out: List[torch.Tensor] = []
    for b in range(B):
        valid = topk_scores[b] >= score_threshold
        r = rows[b][valid]
        c = cols[b][valid]
        s = topk_scores[b][valid]
        if r.numel() == 0:
            out.append(torch.zeros((0, 3), dtype=torch.float32, device=scores.device))
            continue
        dx = offsets[b, 0, r, c]
        dy = offsets[b, 1, r, c]
        x = (c.float() + dx) * output_stride
        y = (r.float() + dy) * output_stride
        out.append(torch.stack([x, y, s], dim=1))
    return out


def rescale_detections(
    detections: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Rescale (x, y) coordinates by 1/scale (working size -> original size)."""
    if detections.numel() == 0:
        return detections
    out = detections.clone()
    out[:, 0] = out[:, 0] / scale
    out[:, 1] = out[:, 1] / scale
    return out
