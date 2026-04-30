# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Tests for the live-feed state machine.

These tests stub out the detection functions so the temporal-filter logic
can be exercised in isolation, without needing a trained model.
"""

from __future__ import annotations

import numpy as np

from dinov3.eval.mesh_hole_detection import live as live_mod
from dinov3.eval.mesh_hole_detection.config import MeshHoleDetectionConfig


# Standard four-corner crosshair geometry for a 1000x1000 frame; identical
# in every test frame so the homography is the identity and any movement of
# detected points is "real".
_CORNERS = np.array(
    [[50, 50], [950, 50], [950, 950], [50, 950]],
    dtype=np.float32,
)


def _make_monitor(monkeypatch, holes_per_frame, persistence=2, baseline_window=2):
    """Build a LiveHoleMonitor whose detection calls return canned arrays.

    `holes_per_frame` is a list; each element is an (N, 3) array of
    (x, y, score) returned for that frame.
    """
    state = {"i": 0}

    def fake_corners(model, image, image_shape, cfg):
        return _CORNERS.copy()

    def fake_holes(model, image, cfg):
        i = state["i"]
        out = holes_per_frame[i] if i < len(holes_per_frame) else np.zeros((0, 3), dtype=np.float32)
        state["i"] = i + 1
        return out.astype(np.float32)

    monkeypatch.setattr(live_mod, "detect_corners", fake_corners)
    monkeypatch.setattr(live_mod, "detect_holes", fake_holes)

    cfg = MeshHoleDetectionConfig(
        match_tolerance_px=2.0,
        persistence_frames=persistence,
        baseline_window=baseline_window,
    )
    return live_mod.LiveHoleMonitor(corner_model=None, hole_model=None, cfg=cfg)


def test_existing_holes_become_baseline_no_event(monkeypatch) -> None:
    # Same hole appears every frame -> goes into baseline -> never reported.
    seq = [np.array([[100.0, 100.0, 0.9]], dtype=np.float32)] * 6
    mon = _make_monitor(monkeypatch, seq, persistence=2, baseline_window=3)
    fired = []
    for i in range(len(seq)):
        res = mon.process(np.zeros((1000, 1000, 3), dtype=np.uint8))
        if res.new_holes_xy.size:
            fired.append((i, res.new_holes_xy.tolist()))
    # The hole is in every frame from the start, so the baseline locks onto it.
    # Even before the baseline window fills, candidate-promotion would only fire
    # if the hole isn't matched against the current baseline -- but since it's
    # the only detection it gets baselined immediately by the consensus rule.
    assert fired == []


def test_new_persistent_hole_fires_after_persistence(monkeypatch) -> None:
    baseline_hole = [100.0, 100.0, 0.9]
    new_hole = [400.0, 400.0, 0.85]
    seq = [
        # Three frames with only the baseline hole — establishes baseline.
        np.array([baseline_hole], dtype=np.float32),
        np.array([baseline_hole], dtype=np.float32),
        np.array([baseline_hole], dtype=np.float32),
        # New hole appears: streak 1 (no fire).
        np.array([baseline_hole, new_hole], dtype=np.float32),
        # Streak 2 -> with persistence_frames=2 this fires.
        np.array([baseline_hole, new_hole], dtype=np.float32),
        # Already in baseline now; should not re-fire.
        np.array([baseline_hole, new_hole], dtype=np.float32),
    ]
    mon = _make_monitor(monkeypatch, seq, persistence=2, baseline_window=3)
    fires_per_frame = []
    for _ in range(len(seq)):
        res = mon.process(np.zeros((1000, 1000, 3), dtype=np.uint8))
        fires_per_frame.append(res.new_holes_xy.tolist())
    # Frames 0..3: no fires; frame 4: one fire; frame 5: no fire.
    assert fires_per_frame[0] == []
    assert fires_per_frame[1] == []
    assert fires_per_frame[2] == []
    assert fires_per_frame[3] == []
    assert len(fires_per_frame[4]) == 1
    fx, fy, fs = fires_per_frame[4][0]
    assert abs(fx - 400.0) < 1e-3 and abs(fy - 400.0) < 1e-3
    assert fires_per_frame[5] == []


def test_transient_glitch_does_not_fire(monkeypatch) -> None:
    baseline_hole = [100.0, 100.0, 0.9]
    glitch = [600.0, 600.0, 0.5]
    seq = [
        np.array([baseline_hole], dtype=np.float32),
        np.array([baseline_hole], dtype=np.float32),
        np.array([baseline_hole], dtype=np.float32),
        # Glitch appears once (streak 1) ...
        np.array([baseline_hole, glitch], dtype=np.float32),
        # ... and is gone the next two frames -> drops out of candidates.
        np.array([baseline_hole], dtype=np.float32),
        np.array([baseline_hole], dtype=np.float32),
    ]
    mon = _make_monitor(monkeypatch, seq, persistence=3, baseline_window=3)
    fires = []
    for _ in range(len(seq)):
        res = mon.process(np.zeros((1000, 1000, 3), dtype=np.uint8))
        if res.new_holes_xy.size:
            fires.append(res.new_holes_xy.tolist())
    assert fires == []


def test_first_frame_initializes_canonical(monkeypatch) -> None:
    seq = [np.array([[123.0, 456.0, 0.7]], dtype=np.float32)]
    mon = _make_monitor(monkeypatch, seq, persistence=2, baseline_window=2)
    assert mon._canonical_corners is None
    mon.process(np.zeros((1000, 1000, 3), dtype=np.uint8))
    assert mon._canonical_corners is not None
    np.testing.assert_allclose(mon._canonical_corners, _CORNERS)
