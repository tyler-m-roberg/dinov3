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


def _hole_color(rng: np.random.Generator, dark_on_light: bool) -> Tuple[int, int, int]:
    """Color of the scene visible *through* a hole.

    Holes look like the scene behind the mesh (sky, ground, distant objects),
    so we sample a wider range than the foreground/background marker helpers
    and allow mild per-channel variation.
    """
    if dark_on_light:
        v = int(rng.integers(0, 100))
    else:
        v = int(rng.integers(160, 256))
    jitter = rng.integers(-12, 13, size=3)
    rgb = np.clip(np.array([v, v, v]) + jitter, 0, 255).astype(int)
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]))


@_register("hole")
def render_hole(size: int, rng: np.random.Generator, dark_on_light: bool = True) -> np.ndarray:
    """Render a torn-mesh hole.

    The hole is an irregular blob — elliptical with a perturbed boundary —
    with feathered alpha (frayed fibers) and optional short tangential dark
    stubs simulating broken threads at the edge. The geometric center of the
    sampled boundary is exactly (size/2, size/2) by construction.
    """
    img = _blank(size)
    c = size // 2
    interior = _hole_color(rng, dark_on_light)

    # Irregular blob: start from an ellipse and perturb its boundary radii
    # using a low-frequency sinusoidal sum so the *centroid* stays at the
    # center.
    rx = float(rng.uniform(0.30, 0.46)) * size
    ry = float(rng.uniform(0.30, 0.46)) * size
    rot = float(rng.uniform(0.0, np.pi))
    n_pts = 64
    thetas = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False, dtype=np.float32)
    # Two paired sinusoids (k and -k) keep the perturbation centroid-preserving.
    pert = np.zeros_like(thetas)
    n_modes = int(rng.integers(2, 5))
    amp_total = float(rng.uniform(0.05, 0.18))
    for _ in range(n_modes):
        k = int(rng.integers(2, 6))
        amp = amp_total * float(rng.uniform(0.4, 1.0))
        phase = float(rng.uniform(0, 2.0 * np.pi))
        pert += amp * np.cos(k * thetas + phase)
    radii_x = rx * (1.0 + pert)
    radii_y = ry * (1.0 + pert)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    # Ellipse points, then rotate by `rot`.
    px = radii_x * cos_t
    py = radii_y * sin_t
    cos_r = np.cos(rot)
    sin_r = np.sin(rot)
    qx = c + px * cos_r - py * sin_r
    qy = c + px * sin_r + py * cos_r
    # Recenter the polygon so its filled-region centroid is at (size/2, size/2).
    # The sinusoidal perturbation is *approximately* centroid-preserving but
    # cross-mode interference can shift the mean by a fraction of a pixel,
    # which would systematically bias sub-pixel ground-truth labels. We
    # measure the centroid of a binary mask and translate.
    mask_tmp = np.zeros((size, size), dtype=np.uint8)
    poly_f = np.stack([qx, qy], axis=1)
    cv2.fillPoly(mask_tmp, [poly_f.round().astype(np.int32)], 255)
    M = cv2.moments(mask_tmp)
    if M["m00"] > 0:
        cx_meas = M["m10"] / M["m00"]
        cy_meas = M["m01"] / M["m00"]
        qx = qx + (c - cx_meas)
        qy = qy + (c - cy_meas)
    poly = np.stack([qx, qy], axis=1).round().astype(np.int32)

    # Fill the blob with the interior color and full alpha.
    cv2.fillPoly(img, [poly], (*interior, 255), lineType=cv2.LINE_AA)

    # Feather the alpha channel to simulate frayed fiber edges.
    alpha = img[:, :, 3]
    feather = max(1, int(size * float(rng.uniform(0.02, 0.08))))
    # Gaussian kernel must be odd.
    k = max(3, feather * 2 + 1)
    if k % 2 == 0:
        k += 1
    alpha = cv2.GaussianBlur(alpha, (k, k), 0)
    img[:, :, 3] = alpha

    # Optional short fiber stubs along the boundary (broken threads). Stubs
    # are rendered in 180°-opposite pairs so that their alpha mass cancels at
    # the centroid: this preserves the contract that the hole's labeled
    # center is the geometric center of the canvas.
    if rng.uniform() < 0.7:
        stub_color = _fg_color(rng, dark_on_light=True)  # fibers are typically dark
        n_pairs = int(rng.integers(1, 4))
        thickness = max(1, int(round(size * 0.015)))
        for _ in range(n_pairs):
            i = int(rng.integers(0, n_pts))
            length = float(rng.uniform(0.04, 0.12)) * size
            for offset in (0, n_pts // 2):
                j = (i + offset) % n_pts
                bx = float(qx[j])
                by = float(qy[j])
                # Outward radial direction from the canvas center.
                rx_dir = bx - c
                ry_dir = by - c
                norm = (rx_dir * rx_dir + ry_dir * ry_dir) ** 0.5 + 1e-6
                rx_dir /= norm
                ry_dir /= norm
                ex = bx + rx_dir * length
                ey = by + ry_dir * length
                cv2.line(
                    img,
                    (int(round(bx)), int(round(by))),
                    (int(round(ex)), int(round(ey))),
                    (*stub_color, 255),
                    thickness,
                    cv2.LINE_AA,
                )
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
