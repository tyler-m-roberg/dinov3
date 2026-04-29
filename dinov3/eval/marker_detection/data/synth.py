# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Procedural calibration-marker renderers.

Each renderer draws a single marker centered at (size/2, size/2) on an RGBA
canvas of shape (size, size, 4) and returns a uint8 numpy array. The center
is *exact* by construction; the caller is responsible for re-projecting the
center under any downstream geometric transform.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

PRIMITIVES: Dict[str, Callable[..., np.ndarray]] = {}


def _register(name: str):
    def deco(fn):
        PRIMITIVES[name] = fn
        return fn

    return deco


def _blank(size: int) -> np.ndarray:
    return np.zeros((size, size, 4), dtype=np.uint8)


def _fg_color(rng: np.random.Generator, dark_on_light: bool) -> Tuple[int, int, int]:
    if dark_on_light:
        v = int(rng.integers(0, 60))
    else:
        v = int(rng.integers(200, 256))
    return (v, v, v)


def _bg_color(rng: np.random.Generator, dark_on_light: bool) -> Tuple[int, int, int]:
    if dark_on_light:
        v = int(rng.integers(180, 256))
    else:
        v = int(rng.integers(0, 80))
    return (v, v, v)


@_register("plus")
def render_plus(size: int, rng: np.random.Generator, dark_on_light: bool = True) -> np.ndarray:
    img = _blank(size)
    c = size // 2
    fg = _fg_color(rng, dark_on_light)
    thickness = max(1, int(size * float(rng.uniform(0.06, 0.18))))
    arm = int(size * float(rng.uniform(0.30, 0.48)))
    cv2.line(img, (c - arm, c), (c + arm, c), (*fg, 255), thickness, cv2.LINE_AA)
    cv2.line(img, (c, c - arm), (c, c + arm), (*fg, 255), thickness, cv2.LINE_AA)
    return img


@_register("cross")
def render_cross(size: int, rng: np.random.Generator, dark_on_light: bool = True) -> np.ndarray:
    img = _blank(size)
    c = size // 2
    fg = _fg_color(rng, dark_on_light)
    thickness = max(1, int(size * float(rng.uniform(0.06, 0.18))))
    arm = int(size * float(rng.uniform(0.30, 0.48)))
    cv2.line(img, (c - arm, c - arm), (c + arm, c + arm), (*fg, 255), thickness, cv2.LINE_AA)
    cv2.line(img, (c - arm, c + arm), (c + arm, c - arm), (*fg, 255), thickness, cv2.LINE_AA)
    return img


@_register("asterisk")
def render_asterisk(size: int, rng: np.random.Generator, dark_on_light: bool = True) -> np.ndarray:
    img = _blank(size)
    c = size // 2
    fg = _fg_color(rng, dark_on_light)
    thickness = max(1, int(size * float(rng.uniform(0.05, 0.14))))
    arm = int(size * float(rng.uniform(0.30, 0.48)))
    n_arms = int(rng.integers(3, 7))
    angle0 = float(rng.uniform(0.0, np.pi))
    for i in range(n_arms):
        a = angle0 + i * np.pi / n_arms
        dx = int(round(arm * np.cos(a)))
        dy = int(round(arm * np.sin(a)))
        cv2.line(img, (c - dx, c - dy), (c + dx, c + dy), (*fg, 255), thickness, cv2.LINE_AA)
    return img


@_register("quadrant")
def render_quadrant(size: int, rng: np.random.Generator, dark_on_light: bool = True) -> np.ndarray:
    """Photogrammetry-style 2x2 quadrant marker (black/white opposite corners)."""
    img = _blank(size)
    fg = _fg_color(rng, dark_on_light)
    bg = _bg_color(rng, dark_on_light)
    c = size // 2
    # Optional outer disk so the marker is circular instead of square.
    use_disk = bool(rng.uniform() < 0.5)
    if use_disk:
        radius = int(size * float(rng.uniform(0.40, 0.49)))
        cv2.circle(img, (c, c), radius, (*bg, 255), thickness=-1, lineType=cv2.LINE_AA)
        # Then draw two opposite quadrants in fg color, masked by the disk.
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.circle(mask, (c, c), radius, 255, thickness=-1, lineType=cv2.LINE_AA)
    else:
        img[:, :, :3] = bg
        img[:, :, 3] = 255
        mask = np.full((size, size), 255, dtype=np.uint8)
    # Top-left + bottom-right are fg (or rotated by 90 degrees).
    flip = bool(rng.uniform() < 0.5)
    fg_mask = np.zeros((size, size), dtype=np.uint8)
    if flip:
        fg_mask[:c, c:] = 255
        fg_mask[c:, :c] = 255
    else:
        fg_mask[:c, :c] = 255
        fg_mask[c:, c:] = 255
    fg_mask = cv2.bitwise_and(fg_mask, mask)
    img[fg_mask > 0, 0] = fg[0]
    img[fg_mask > 0, 1] = fg[1]
    img[fg_mask > 0, 2] = fg[2]
    img[fg_mask > 0, 3] = 255
    return img


@_register("concentric")
def render_concentric(size: int, rng: np.random.Generator, dark_on_light: bool = True) -> np.ndarray:
    img = _blank(size)
    c = size // 2
    fg = _fg_color(rng, dark_on_light)
    bg = _bg_color(rng, dark_on_light)
    n_rings = int(rng.integers(1, 4))
    outer = int(size * float(rng.uniform(0.40, 0.49)))
    # Alternate fg/bg fills from outside in.
    radii = np.linspace(outer, max(2, outer // 4), num=2 * n_rings + 1).astype(int)
    for i, r in enumerate(radii):
        color = (*fg, 255) if i % 2 == 0 else (*bg, 255)
        cv2.circle(img, (c, c), int(r), color, thickness=-1, lineType=cv2.LINE_AA)
    return img


@_register("disk")
def render_disk(size: int, rng: np.random.Generator, dark_on_light: bool = True) -> np.ndarray:
    img = _blank(size)
    c = size // 2
    fg = _fg_color(rng, dark_on_light)
    radius = int(size * float(rng.uniform(0.25, 0.48)))
    cv2.circle(img, (c, c), radius, (*fg, 255), thickness=-1, lineType=cv2.LINE_AA)
    return img


@_register("ring")
def render_ring(size: int, rng: np.random.Generator, dark_on_light: bool = True) -> np.ndarray:
    img = _blank(size)
    c = size // 2
    fg = _fg_color(rng, dark_on_light)
    outer = int(size * float(rng.uniform(0.35, 0.49)))
    thickness = max(1, int(size * float(rng.uniform(0.06, 0.18))))
    cv2.circle(img, (c, c), outer, (*fg, 255), thickness=thickness, lineType=cv2.LINE_AA)
    return img


def render_marker(
    name: str,
    size: int,
    rng: np.random.Generator,
    dark_on_light: Optional[bool] = None,
) -> np.ndarray:
    if name not in PRIMITIVES:
        raise KeyError(f"Unknown marker primitive: {name!r}. Known: {sorted(PRIMITIVES)}")
    if dark_on_light is None:
        dark_on_light = bool(rng.uniform() < 0.5)
    return PRIMITIVES[name](size, rng, dark_on_light=dark_on_light)


def list_primitives() -> List[str]:
    return sorted(PRIMITIVES)
