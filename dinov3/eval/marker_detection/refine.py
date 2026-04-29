# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Optional stage-2 refinement: re-run the same head on a 2x upsampled crop.

The default pipeline is single-pass (heatmap + offset at stride 8) and meets
the ~1 px target. This module is opt-in for callers that want to chase
sub-pixel accuracy without retraining: each detection becomes the center of
a small ROI, the ROI is upsampled, the *same* frozen backbone + head is
applied, and the strongest peak inside the ROI replaces the original
detection.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from dinov3.eval.marker_detection.config import MarkerDetectionConfig
from dinov3.eval.marker_detection.decode import decode_heatmap
from dinov3.eval.marker_detection.models.wrapper import BackboneWithMarkerHead


@torch.no_grad()
def refine_detections(
    model: BackboneWithMarkerHead,
    image: torch.Tensor,
    detections: torch.Tensor,
    cfg: Optional[MarkerDetectionConfig] = None,
    crop_size: int = 64,
    upsample: int = 2,
) -> torch.Tensor:
    """Refine detections by re-encoding upsampled ROIs.

    Args:
        image: ``(3, H, W)`` normalized tensor at *working* resolution.
        detections: ``(N, 3)`` ``(x, y, score)`` in *working* pixels.
        crop_size: ROI side in working-resolution pixels.
    Returns:
        ``(N, 3)`` refined detections in working pixels (or the originals if a
        ROI is fully outside the image).
    """
    if cfg is None:
        cfg = model.cfg
    if detections.numel() == 0:
        return detections
    device = next(model.parameters()).device
    image = image.to(device)
    _, H, W = image.shape
    half = crop_size // 2
    refined = detections.clone()
    for i in range(detections.shape[0]):
        x, y, s = detections[i].tolist()
        x0 = int(round(x - half))
        y0 = int(round(y - half))
        x1 = x0 + crop_size
        y1 = y0 + crop_size
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            continue
        crop = image[:, y0:y1, x0:x1].unsqueeze(0)
        crop = F.interpolate(crop, scale_factor=upsample, mode="bilinear", align_corners=False)
        # Pad to multiple of patch_size.
        ch, cw = crop.shape[-2:]
        ph = (cfg.patch_size - ch % cfg.patch_size) % cfg.patch_size
        pw = (cfg.patch_size - cw % cfg.patch_size) % cfg.patch_size
        if ph or pw:
            crop = F.pad(crop, (0, pw, 0, ph), mode="reflect")
        preds = model(crop)
        dets = decode_heatmap(
            preds["heatmap_logits"],
            preds["offset_logits"],
            output_stride=cfg.output_stride,
            score_threshold=cfg.score_threshold,
            top_k=1,
            nms_kernel=cfg.nms_kernel,
        )[0]
        if dets.numel() == 0:
            continue
        # Pick the peak closest to the ROI center; map back to image coords.
        cx_in_roi = ch / 2.0
        cy_in_roi = ch / 2.0
        d2 = (dets[:, 0] - cx_in_roi) ** 2 + (dets[:, 1] - cy_in_roi) ** 2
        best = int(torch.argmin(d2).item())
        rx, ry, rs = dets[best].tolist()
        # Map ROI pixel -> working-resolution pixel.
        x_new = x0 + rx / upsample
        y_new = y0 + ry / upsample
        refined[i] = torch.tensor([x_new, y_new, max(s, rs)], dtype=refined.dtype)
    return refined
