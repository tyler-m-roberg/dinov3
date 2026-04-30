# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Geometric registration: corner ordering, homography, point/image warping.

The four crosshair calibration markers are detected by the corner head and
then ordered TL → TR → BR → BL so that a 4-point homography can be fit
between two frames.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order four 2-D points as (top-left, top-right, bottom-right, bottom-left).

    Sort by y to split top vs bottom; then by x within each half. This works
    as long as the four corners are not severely rotated past 45° (i.e. the
    nominal rectangle is upright). For the use case (a fixed outdoor camera
    looking at a mesh frame), that assumption holds.

    Args:
        points: ``(4, 2)`` array of ``(x, y)`` coordinates.

    Returns:
        ``(4, 2)`` float32 array ordered TL, TR, BR, BL.
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError(f"Expected shape (4, 2), got {pts.shape}")
    sorted_y = pts[pts[:, 1].argsort(kind="stable")]
    top = sorted_y[:2]
    bot = sorted_y[2:]
    top = top[top[:, 0].argsort(kind="stable")]
    bot = bot[bot[:, 0].argsort(kind="stable")]
    tl, tr = top[0], top[1]
    bl, br = bot[0], bot[1]
    return np.stack([tl, tr, br, bl], axis=0).astype(np.float32)


def compute_homography(src_corners: np.ndarray, dst_corners: np.ndarray) -> np.ndarray:
    """Fit a 3x3 homography mapping ``src_corners`` onto ``dst_corners``.

    Both inputs must be ordered consistently (e.g. via :func:`order_corners`).

    Args:
        src_corners: ``(4, 2)`` source points.
        dst_corners: ``(4, 2)`` destination points.

    Returns:
        ``(3, 3)`` homography matrix, float64.
    """
    src = np.asarray(src_corners, dtype=np.float32).reshape(4, 2)
    dst = np.asarray(dst_corners, dtype=np.float32).reshape(4, 2)
    H = cv2.getPerspectiveTransform(src, dst)
    return H.astype(np.float64)


def warp_points(points: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to a set of 2-D points.

    Args:
        points: ``(N, 2)`` array of ``(x, y)``.
        H: ``(3, 3)`` homography.

    Returns:
        ``(N, 2)`` warped points.
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return pts.reshape(0, 2)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected (N, 2), got {pts.shape}")
    homog = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float32)], axis=1)
    warped = (H.astype(np.float32) @ homog.T).T  # (N, 3)
    w = warped[:, 2:3]
    # Guard against division by zero for degenerate cases.
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return (warped[:, :2] / w).astype(np.float32)


def warp_image(image: np.ndarray, H: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Warp ``image`` with homography ``H`` into an output of ``(W, H)`` ``size``.

    The argument order matches ``cv2.warpPerspective``.
    """
    return cv2.warpPerspective(image, H, size, flags=cv2.INTER_LINEAR)


def select_four_corners(detections_xy: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
    """Pick the four detections most likely to be the calibration corners.

    When the corner head returns more than four detections (e.g. because the
    score threshold was set generously), we choose the four whose positions
    sit closest to the four image corners. This is robust to spurious
    detections in the interior of the frame.

    Args:
        detections_xy: ``(N, 2)`` or ``(N, 3)`` (x, y[, score]).
        image_shape: ``(H, W)`` of the frame.

    Returns:
        ``(4, 2)`` ordered as TL, TR, BR, BL.

    Raises:
        ValueError: if fewer than four detections were provided.
    """
    pts = np.asarray(detections_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError(f"Expected (N, >=2), got {pts.shape}")
    if pts.shape[0] < 4:
        raise ValueError(
            f"Need at least 4 corner detections; got {pts.shape[0]}. "
            "Lower the corner score threshold or retrain the corner head."
        )
    H_img, W_img = image_shape
    img_corners = np.array(
        [[0, 0], [W_img - 1, 0], [W_img - 1, H_img - 1], [0, H_img - 1]],
        dtype=np.float32,
    )
    chosen = []
    used = set()
    for ic in img_corners:
        d = np.linalg.norm(pts[:, :2] - ic[None, :], axis=1)
        # Mask out already-chosen indices.
        for idx in used:
            d[idx] = np.inf
        i = int(np.argmin(d))
        used.add(i)
        chosen.append(pts[i, :2])
    chosen_arr = np.stack(chosen, axis=0).astype(np.float32)
    # The selection above already produced TL, TR, BR, BL by construction
    # (we iterated img_corners in that order), but re-run order_corners to be
    # defensive against pathological detections (e.g. two near the same
    # image corner).
    return order_corners(chosen_arr)
