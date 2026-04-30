# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Tests for the greedy nearest-neighbor matcher."""

from __future__ import annotations

import numpy as np

from dinov3.eval.mesh_hole_detection.pipeline import match_detections


def test_one_to_one_within_tolerance() -> None:
    before = np.array([[10, 10], [50, 50], [100, 100]], dtype=np.float32)
    after = np.array([[10.5, 9.7], [49.6, 50.2], [99.0, 101.0]], dtype=np.float32)
    matches, ub, ua = match_detections(before, after, tolerance_px=2.0)
    assert sorted(matches) == [(0, 0), (1, 1), (2, 2)]
    assert ub == []
    assert ua == []


def test_unmatched_after_is_new_hole() -> None:
    before = np.array([[10, 10], [50, 50]], dtype=np.float32)
    after = np.array([[10.2, 10.1], [50.0, 50.0], [200, 200]], dtype=np.float32)
    matches, ub, ua = match_detections(before, after, tolerance_px=1.0)
    assert sorted(matches) == [(0, 0), (1, 1)]
    assert ub == []
    assert ua == [2]


def test_tolerance_excludes_far_pair() -> None:
    before = np.array([[10, 10]], dtype=np.float32)
    after = np.array([[20, 10]], dtype=np.float32)  # 10 px away
    matches, ub, ua = match_detections(before, after, tolerance_px=5.0)
    assert matches == []
    assert ub == [0]
    assert ua == [0]


def test_greedy_picks_closest_first() -> None:
    # before[0] is roughly equidistant to after[0] and after[1]; before[1]
    # is much closer to after[1]. The greedy algorithm should pair
    # (1, 1) first (smallest distance) then (0, 0).
    before = np.array([[0, 0], [10, 0]], dtype=np.float32)
    after = np.array([[0.5, 0.0], [10.05, 0.0]], dtype=np.float32)
    matches, _ub, _ua = match_detections(before, after, tolerance_px=2.0)
    assert sorted(matches) == [(0, 0), (1, 1)]


def test_empty_inputs() -> None:
    bef = np.zeros((0, 2), dtype=np.float32)
    aft = np.array([[1.0, 2.0]], dtype=np.float32)
    matches, ub, ua = match_detections(bef, aft, tolerance_px=1.0)
    assert matches == []
    assert ub == []
    assert ua == [0]
