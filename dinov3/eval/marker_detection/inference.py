# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Inference utilities for the marker-detection pipeline.

The main entry point :func:`detect_markers` accepts a path or a preloaded
tensor and returns a list of (x, y, score) detections in the *original*
image coordinate frame. Large images are processed via tiled inference so
GPU memory stays bounded.
"""

from __future__ import annotations

import math
import os
from typing import List, Optional, Tuple, Union

import numpy as np
import torch

from dinov3.eval.marker_detection.config import MarkerDetectionConfig
from dinov3.eval.marker_detection.data.dataset import load_image_for_inference
from dinov3.eval.marker_detection.decode import decode_heatmap, heatmap_nms, rescale_detections
from dinov3.eval.marker_detection.models.wrapper import BackboneWithMarkerHead


def load_model_from_checkpoint(
    ckpt_path: str,
    cfg: Optional[MarkerDetectionConfig] = None,
    device: Optional[torch.device] = None,
) -> Tuple[BackboneWithMarkerHead, MarkerDetectionConfig]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    if cfg is None:
        cfg_dict = ckpt.get("config")
        if cfg_dict is None:
            raise ValueError(
                "Checkpoint has no embedded config; pass `cfg=` explicitly."
            )
        cfg = MarkerDetectionConfig(**cfg_dict)
    model = BackboneWithMarkerHead(cfg).to(device)
    model.head.load_state_dict(ckpt["head"])
    model.eval()
    return model, cfg


def _forward_once(
    model: BackboneWithMarkerHead,
    image: torch.Tensor,
    cfg: MarkerDetectionConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (heatmap_logits, offset_logits) for a single (3, H, W) tensor."""
    device = next(model.parameters()).device
    if image.dim() == 3:
        image = image.unsqueeze(0)
    image = image.to(device)
    with torch.no_grad():
        preds = model(image)
    return preds["heatmap_logits"], preds["offset_logits"]


def _tiled_forward(
    model: BackboneWithMarkerHead,
    image: torch.Tensor,
    cfg: MarkerDetectionConfig,
    tile: int = 1024,
    overlap: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sliding-window forward with max-blending of heatmap logits."""
    _, H, W = image.shape
    stride = tile - overlap
    H_out = H // cfg.output_stride
    W_out = W // cfg.output_stride
    device = next(model.parameters()).device
    # We blend logits in the *probability* space using max so peaks survive.
    hm_full = torch.full((1, H_out, W_out), -1e4, device=device)
    off_full = torch.zeros((2, H_out, W_out), device=device)
    weight = torch.zeros((1, H_out, W_out), device=device)
    pad = cfg.patch_size
    ys = list(range(0, max(1, H - tile + 1), stride))
    if not ys or ys[-1] + tile < H:
        ys.append(max(0, H - tile))
    xs = list(range(0, max(1, W - tile + 1), stride))
    if not xs or xs[-1] + tile < W:
        xs.append(max(0, W - tile))
    for y0 in ys:
        for x0 in xs:
            y1 = min(H, y0 + tile)
            x1 = min(W, x0 + tile)
            crop = image[:, y0:y1, x0:x1]
            # Pad to multiple of patch_size.
            ch, cw = crop.shape[-2:]
            ph = (cfg.patch_size - ch % cfg.patch_size) % cfg.patch_size
            pw = (cfg.patch_size - cw % cfg.patch_size) % cfg.patch_size
            if ph or pw:
                crop = torch.nn.functional.pad(crop, (0, pw, 0, ph), mode="reflect")
            hm, off = _forward_once(model, crop, cfg)
            # Crop output to the un-padded region.
            oh = ch // cfg.output_stride
            ow = cw // cfg.output_stride
            hm = hm[0, :, :oh, :ow]
            off = off[0, :, :oh, :ow]
            yo = y0 // cfg.output_stride
            xo = x0 // cfg.output_stride
            # Max-blend the heatmap (in logit space).
            target = hm_full[:, yo:yo + oh, xo:xo + ow]
            hm_full[:, yo:yo + oh, xo:xo + ow] = torch.maximum(target, hm)
            # Average-blend the offset where it overlaps.
            off_full[:, yo:yo + oh, xo:xo + ow] += off
            weight[:, yo:yo + oh, xo:xo + ow] += 1
    weight = weight.clamp(min=1.0)
    off_full = off_full / weight
    return hm_full.unsqueeze(0), off_full.unsqueeze(0)


def detect_markers(
    model: BackboneWithMarkerHead,
    image: Union[str, torch.Tensor],
    cfg: Optional[MarkerDetectionConfig] = None,
    tile: int = 1024,
    overlap: int = 128,
) -> torch.Tensor:
    """Run the marker-detection pipeline.

    Args:
        model: trained :class:`BackboneWithMarkerHead`.
        image: path to a file, or a preloaded ``(3, H, W)`` normalized tensor.
        cfg: defaults to the model's own config.
        tile / overlap: tiling parameters in working-resolution pixels.
    Returns:
        Tensor of shape ``(N, 3)``: (x, y, score) in *original* image pixels.
    """
    if cfg is None:
        cfg = model.cfg
    if isinstance(image, str):
        tensor, (orig_h, orig_w), scale = load_image_for_inference(
            image, long_side=cfg.inference_long_side, patch_size=cfg.patch_size
        )
    else:
        tensor = image
        orig_h, orig_w = image.shape[-2:]
        scale = 1.0
    _, H, W = tensor.shape
    if max(H, W) <= tile:
        hm, off = _forward_once(model, tensor, cfg)
    else:
        hm, off = _tiled_forward(model, tensor, cfg, tile=tile, overlap=overlap)
    dets = decode_heatmap(
        hm,
        off,
        output_stride=cfg.output_stride,
        score_threshold=cfg.score_threshold,
        top_k=cfg.top_k,
        nms_kernel=cfg.nms_kernel,
    )[0]
    dets = rescale_detections(dets, scale)
    return dets.detach().cpu()


def overlay_detections(
    image_path: str,
    detections: torch.Tensor,
    out_path: str,
    radius: int = 6,
) -> None:
    """Save a visualization of detected centers."""
    import cv2

    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(image_path)
    arr = detections.numpy() if isinstance(detections, torch.Tensor) else detections
    for x, y, s in arr:
        cv2.circle(img, (int(round(x)), int(round(y))), radius, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(img, (int(round(x)), int(round(y))), 1, (0, 0, 255), -1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, img)
