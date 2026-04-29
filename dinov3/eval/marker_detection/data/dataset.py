# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Synthetic dataset that generates calibration-marker images on the fly.

Each sample is built by:
  1. Sampling a background (natural image if a background dir is provided,
     otherwise procedural noise/gradient).
  2. Pasting N random markers onto the background, each with a random size,
     rotation, and contrast polarity. Centers are recorded in image pixel
     coordinates.
  3. Optionally applying photometric augmentation (the geometric augmentation
     is implicit in the rotation applied at paste time).

Targets are built in :func:`build_targets` and consist of:
  * ``heatmap``: (1, H_out, W_out) Gaussian-blurred peaks in [0, 1]
  * ``offset``: (2, H_out, W_out) sub-cell (dx, dy) in [0, 1]
  * ``offset_mask``: (1, H_out, W_out) 1 at positive cells, 0 elsewhere.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from dinov3.data.transforms import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from dinov3.eval.marker_detection.config import MarkerDetectionConfig
from dinov3.eval.marker_detection.data.synth import render_marker

_MEAN = np.array(IMAGENET_DEFAULT_MEAN, dtype=np.float32).reshape(1, 1, 3)
_STD = np.array(IMAGENET_DEFAULT_STD, dtype=np.float32).reshape(1, 1, 3)


@dataclass
class Sample:
    image: torch.Tensor  # (3, H, W) float32, ImageNet-normalized
    centers: np.ndarray  # (N, 2) float32, (x, y) in image pixel coords
    heatmap: torch.Tensor  # (1, H_out, W_out)
    offset: torch.Tensor  # (2, H_out, W_out)
    offset_mask: torch.Tensor  # (1, H_out, W_out)


def _list_image_files(root: str) -> List[str]:
    if not root:
        return []
    if not os.path.isdir(root):
        return []
    out: List[str] = []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for dirpath, _, fnames in os.walk(root):
        for n in fnames:
            if os.path.splitext(n)[1].lower() in exts:
                out.append(os.path.join(dirpath, n))
    return out


def _load_random_background(
    rng: np.random.Generator,
    paths: Sequence[str],
    size: int,
) -> np.ndarray:
    """Returns a (size, size, 3) uint8 BGR image."""
    if paths:
        path = str(rng.choice(paths))
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            return _procedural_background(rng, size)
        # Random crop to a square then resize.
        h, w = img.shape[:2]
        s = min(h, w)
        if s > size:
            top = int(rng.integers(0, h - s + 1))
            left = int(rng.integers(0, w - s + 1))
            img = img[top : top + s, left : left + s]
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        return img
    return _procedural_background(rng, size)


def _procedural_background(rng: np.random.Generator, size: int) -> np.ndarray:
    kind = int(rng.integers(0, 3))
    if kind == 0:
        # Gaussian noise around a random gray.
        base = int(rng.integers(40, 220))
        noise_std = float(rng.uniform(2.0, 25.0))
        img = np.clip(rng.normal(base, noise_std, size=(size, size, 3)), 0, 255).astype(np.uint8)
    elif kind == 1:
        # Smooth gradient.
        a = rng.uniform(20, 230, size=3)
        b = rng.uniform(20, 230, size=3)
        t = np.linspace(0.0, 1.0, size)
        if rng.uniform() < 0.5:
            grad = (a[None, None, :] * (1 - t)[None, :, None] + b[None, None, :] * t[None, :, None])
        else:
            grad = (a[None, None, :] * (1 - t)[:, None, None] + b[None, None, :] * t[:, None, None])
        grad = np.broadcast_to(grad, (size, size, 3)).copy()
        img = np.clip(grad + rng.normal(0, 3, grad.shape), 0, 255).astype(np.uint8)
    else:
        # Low-frequency Perlin-ish via downsample-upsample of noise.
        small = rng.uniform(40, 220, size=(8, 8, 3)).astype(np.float32)
        img = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
        img = np.clip(img + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)
    return img


def _rotate_marker(
    marker: np.ndarray, angle_deg: float, rng: np.random.Generator
) -> np.ndarray:
    h, w = marker.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle_deg), 1.0)
    rotated = cv2.warpAffine(
        marker,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return rotated


def _alpha_paste(
    bg: np.ndarray, fg_rgba: np.ndarray, top: int, left: int
) -> None:
    """In-place alpha composite of fg_rgba onto bg (BGR uint8)."""
    H, W = bg.shape[:2]
    fh, fw = fg_rgba.shape[:2]
    y0 = max(0, top)
    x0 = max(0, left)
    y1 = min(H, top + fh)
    x1 = min(W, left + fw)
    if y0 >= y1 or x0 >= x1:
        return
    fy0 = y0 - top
    fx0 = x0 - left
    fy1 = fy0 + (y1 - y0)
    fx1 = fx0 + (x1 - x0)
    fg = fg_rgba[fy0:fy1, fx0:fx1]
    alpha = fg[:, :, 3:4].astype(np.float32) / 255.0
    fg_bgr = fg[:, :, :3].astype(np.float32)
    region = bg[y0:y1, x0:x1].astype(np.float32)
    composited = alpha * fg_bgr + (1.0 - alpha) * region
    bg[y0:y1, x0:x1] = np.clip(composited, 0, 255).astype(np.uint8)


def _photometric_augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.astype(np.float32)
    # Brightness / contrast.
    alpha = float(rng.uniform(0.7, 1.3))
    beta = float(rng.uniform(-25.0, 25.0))
    out = out * alpha + beta
    # Per-channel jitter.
    out += rng.uniform(-10, 10, size=3)
    # Gaussian blur.
    if rng.uniform() < 0.4:
        k = int(rng.choice([3, 5, 7]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    # Additive noise.
    if rng.uniform() < 0.5:
        out += rng.normal(0, float(rng.uniform(1.0, 8.0)), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def _gaussian_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(round(3.0 * sigma)))
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    g = np.exp(-(coords**2) / (2.0 * sigma * sigma))
    kernel = g[:, None] * g[None, :]
    kernel /= kernel.max()
    return kernel


def build_targets(
    centers_xy: np.ndarray,
    image_size: int,
    output_stride: int,
    sigma: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    H_out = image_size // output_stride
    W_out = image_size // output_stride
    heatmap = np.zeros((H_out, W_out), dtype=np.float32)
    offset = np.zeros((2, H_out, W_out), dtype=np.float32)
    mask = np.zeros((H_out, W_out), dtype=np.float32)
    if centers_xy.size:
        kernel = _gaussian_kernel(sigma)
        kr = kernel.shape[0] // 2
        for x, y in centers_xy:
            cx = x / output_stride
            cy = y / output_stride
            ix = int(np.floor(cx))
            iy = int(np.floor(cy))
            if not (0 <= ix < W_out and 0 <= iy < H_out):
                continue
            # Splat Gaussian using "max" merge so overlapping markers don't fade.
            x0 = max(0, ix - kr)
            y0 = max(0, iy - kr)
            x1 = min(W_out, ix + kr + 1)
            y1 = min(H_out, iy + kr + 1)
            kx0 = x0 - (ix - kr)
            ky0 = y0 - (iy - kr)
            kx1 = kx0 + (x1 - x0)
            ky1 = ky0 + (y1 - y0)
            patch = kernel[ky0:ky1, kx0:kx1]
            heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], patch)
            # Sub-cell offset.
            offset[0, iy, ix] = cx - ix
            offset[1, iy, ix] = cy - iy
            mask[iy, ix] = 1.0
    return (
        torch.from_numpy(heatmap).unsqueeze(0),
        torch.from_numpy(offset),
        torch.from_numpy(mask).unsqueeze(0),
    )


def _normalize(image_uint8_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(image_uint8_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - _MEAN) / _STD
    return torch.from_numpy(rgb.transpose(2, 0, 1)).contiguous()


def _place_markers(
    cfg: MarkerDetectionConfig,
    rng: np.random.Generator,
    bg: np.ndarray,
) -> np.ndarray:
    H, W = bg.shape[:2]
    n = int(rng.integers(cfg.markers_per_image[0], cfg.markers_per_image[1] + 1))
    # Reject-sample placements that leave the marker fully inside the image.
    centers: List[Tuple[float, float]] = []
    placed_boxes: List[Tuple[int, int, int, int]] = []
    margin = 4
    primitives = cfg.primitive_types
    for _ in range(n):
        size = int(rng.integers(cfg.marker_size_px[0], cfg.marker_size_px[1] + 1))
        # Render at 2x then downscale for nicer anti-aliasing.
        m = render_marker(rng.choice(primitives), size * 2, rng)
        m = cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA)
        angle = float(rng.uniform(0, 360))
        m = _rotate_marker(m, angle, rng)
        # Random placement that keeps the center inside [margin, W - margin].
        for _try in range(8):
            cx = float(rng.uniform(margin, W - margin))
            cy = float(rng.uniform(margin, H - margin))
            top = int(round(cy - size / 2.0))
            left = int(round(cx - size / 2.0))
            box = (left, top, left + size, top + size)
            # Avoid heavy overlap with previously placed markers (>=50% IoU).
            ok = True
            for pb in placed_boxes:
                ix0 = max(box[0], pb[0])
                iy0 = max(box[1], pb[1])
                ix1 = min(box[2], pb[2])
                iy1 = min(box[3], pb[3])
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    union = size * size + (pb[2] - pb[0]) * (pb[3] - pb[1]) - inter
                    if inter / max(union, 1) > 0.5:
                        ok = False
                        break
            if ok:
                placed_boxes.append(box)
                centers.append((cx, cy))
                _alpha_paste(bg, m, top, left)
                break
    return np.array(centers, dtype=np.float32).reshape(-1, 2)


class SyntheticMarkerDataset(Dataset):
    """Infinite synthetic dataset. ``__len__`` is reported as ``epoch_size``."""

    def __init__(
        self,
        cfg: MarkerDetectionConfig,
        epoch_size: int = 10000,
        background_dir: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg
        self.epoch_size = epoch_size
        self.background_paths = _list_image_files(
            background_dir if background_dir is not None else cfg.background_dir
        )
        self._base_seed = seed

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int):
        # Per-sample RNG so workers + processes produce reproducible draws.
        rng = np.random.default_rng(self._base_seed + idx + 1)
        size = self.cfg.image_size
        bg = _load_random_background(rng, self.background_paths, size)
        centers = _place_markers(self.cfg, rng, bg)
        bg = _photometric_augment(bg, rng)
        image = _normalize(bg)
        heatmap, offset, mask = build_targets(
            centers,
            image_size=size,
            output_stride=self.cfg.output_stride,
            sigma=self.cfg.target_sigma,
        )
        return {
            "image": image,
            "centers": torch.from_numpy(centers),
            "heatmap": heatmap,
            "offset": offset,
            "offset_mask": mask,
        }


def collate(batch: List[dict]) -> dict:
    out = {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "heatmap": torch.stack([b["heatmap"] for b in batch], dim=0),
        "offset": torch.stack([b["offset"] for b in batch], dim=0),
        "offset_mask": torch.stack([b["offset_mask"] for b in batch], dim=0),
        # Centers vary per image: keep them as a list.
        "centers": [b["centers"] for b in batch],
    }
    return out


def load_image_for_inference(
    path: str, long_side: int, patch_size: int = 16
) -> Tuple[torch.Tensor, Tuple[int, int], float]:
    """Load and preprocess an image for inference.

    Returns ``(tensor, (orig_h, orig_w), scale)`` where ``scale`` is the
    factor applied to the original image, so original = working / scale.
    The resulting tensor is padded to the next multiple of ``patch_size``.
    """
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img)  # HWC, RGB
    h, w = arr.shape[:2]
    long = max(h, w)
    scale = long_side / float(long)
    new_h = int(round(h * scale))
    new_w = int(round(w * scale))
    arr = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    pad_h = (patch_size - new_h % patch_size) % patch_size
    pad_w = (patch_size - new_w % patch_size) % patch_size
    if pad_h or pad_w:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    rgb = arr.astype(np.float32) / 255.0
    rgb = (rgb - _MEAN) / _STD
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).contiguous()
    return tensor, (h, w), scale
