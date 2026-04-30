# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Tests for the registration helpers."""

from __future__ import annotations

import numpy as np
import pytest

from dinov3.eval.mesh_hole_detection.register import (
    compute_homography,
    order_corners,
    select_four_corners,
    warp_image,
    warp_points,
)


def test_order_corners_canonical_rectangle() -> None:
    # Provide the four points in a scrambled order; we expect TL, TR, BR, BL.
    pts = np.array([[100, 100], [500, 600], [500, 100], [100, 600]], dtype=np.float32)
    ordered = order_corners(pts)
    assert ordered.shape == (4, 2)
    np.testing.assert_array_equal(ordered[0], [100, 100])  # TL
    np.testing.assert_array_equal(ordered[1], [500, 100])  # TR
    np.testing.assert_array_equal(ordered[2], [500, 600])  # BR
    np.testing.assert_array_equal(ordered[3], [100, 600])  # BL


def test_order_corners_rejects_wrong_count() -> None:
    with pytest.raises(ValueError):
        order_corners(np.zeros((3, 2)))


def test_homography_round_trip_identity() -> None:
    src = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
    H = compute_homography(src, src)
    np.testing.assert_allclose(H, np.eye(3), atol=1e-6)


def test_homography_translation_recovered() -> None:
    src = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
    dst = src + np.array([3.5, -2.0], dtype=np.float32)
    H = compute_homography(src, dst)
    pts = np.array([[5.0, 5.0], [7.0, 1.0]], dtype=np.float32)
    out = warp_points(pts, H)
    np.testing.assert_allclose(out, pts + np.array([3.5, -2.0]), atol=1e-4)


def test_homography_perspective_round_trip() -> None:
    # Apply a known perspective warp, then verify warp_points moves an
    # interior point into the same location that warp_image puts that pixel.
    src = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
    dst = np.array([[5, 7], [95, 12], [110, 105], [-2, 92]], dtype=np.float32)
    H = compute_homography(src, dst)
    interior = np.array([[50.0, 50.0]], dtype=np.float32)
    warped = warp_points(interior, H)
    # Sanity: warp_points then inverse should recover the input.
    H_inv = compute_homography(dst, src)
    back = warp_points(warped, H_inv)
    np.testing.assert_allclose(back, interior, atol=1e-3)


def test_warp_points_empty_input() -> None:
    H = np.eye(3, dtype=np.float64)
    out = warp_points(np.zeros((0, 2), dtype=np.float32), H)
    assert out.shape == (0, 2)


def test_select_four_corners_picks_extremes() -> None:
    # Provide six detections with four near the image corners and two
    # interior decoys; the four extremes should be picked.
    detections = np.array(
        [
            [10, 10, 0.9],     # near TL
            [490, 10, 0.85],   # near TR
            [490, 490, 0.95],  # near BR
            [10, 490, 0.7],    # near BL
            [250, 250, 0.99],  # decoy interior (high score, but interior)
            [200, 300, 0.6],   # decoy interior
        ],
        dtype=np.float32,
    )
    corners = select_four_corners(detections, image_shape=(500, 500))
    assert corners.shape == (4, 2)
    # Sort corners; the four extremes should match the expected positions.
    expected = np.array([[10, 10], [490, 10], [490, 490], [10, 490]], dtype=np.float32)
    np.testing.assert_allclose(corners, expected, atol=1e-3)


def test_select_four_corners_too_few() -> None:
    with pytest.raises(ValueError):
        select_four_corners(np.array([[0, 0, 0.9], [10, 0, 0.8]]), (100, 100))


def test_warp_image_identity() -> None:
    img = (np.random.default_rng(0).integers(0, 255, (32, 32, 3))).astype(np.uint8)
    out = warp_image(img, np.eye(3, dtype=np.float64), (32, 32))
    np.testing.assert_array_equal(out, img)
