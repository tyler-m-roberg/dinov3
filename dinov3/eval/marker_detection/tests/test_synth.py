# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Tests that verify renderer correctness and target construction."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dinov3.eval.marker_detection.config import MarkerDetectionConfig
from dinov3.eval.marker_detection.data.dataset import (
    SyntheticMarkerDataset,
    build_targets,
    collate,
)
from dinov3.eval.marker_detection.data.synth import list_primitives, render_marker


@pytest.mark.parametrize("name", list_primitives())
def test_render_each_primitive(name: str) -> None:
    rng = np.random.default_rng(0)
    img = render_marker(name, size=64, rng=rng)
    assert img.shape == (64, 64, 4)
    assert img.dtype == np.uint8
    assert img[..., 3].max() > 0, "Marker has empty alpha channel"


def test_hole_renderer_centroid_aligned_to_canvas_center() -> None:
    """The hole renderer must keep its alpha-mass centroid at the canvas
    center used by the rest of the pipeline; otherwise sub-pixel
    ground-truth labels are systematically biased.

    All primitives in this module place their center at pixel index
    ``size // 2`` (the same convention used by ``_place_markers`` when
    pasting onto a background). cv2 image moments report centroids at
    pixel-index coordinates, so the expected centroid is ``size // 2``.
    """
    size = 128
    expected = size // 2  # 64 for size=128 — matches the renderer convention
    drifts_x = []
    drifts_y = []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        img = render_marker("hole", size=size, rng=rng)
        alpha = img[..., 3].astype(np.float32)
        if alpha.sum() <= 0:
            continue
        ys, xs = np.indices(alpha.shape, dtype=np.float32)
        cx = float((alpha * xs).sum() / alpha.sum())
        cy = float((alpha * ys).sum() / alpha.sum())
        drifts_x.append(cx - expected)
        drifts_y.append(cy - expected)
    # Per-sample drift < 1.5 px; aggregate drift sub-half-pixel.
    assert max(abs(d) for d in drifts_x) < 1.5, drifts_x
    assert max(abs(d) for d in drifts_y) < 1.5, drifts_y
    assert abs(np.mean(drifts_x)) < 0.4
    assert abs(np.mean(drifts_y)) < 0.4


def test_target_construction_centers_to_correct_cell() -> None:
    centers = np.array([[64.0, 32.0], [96.0, 96.0]], dtype=np.float32)
    hm, off, mask = build_targets(centers, image_size=128, output_stride=8, sigma=1.0)
    assert hm.shape == (1, 16, 16)
    assert off.shape == (2, 16, 16)
    assert mask.shape == (1, 16, 16)
    # First center -> cell (col=8, row=4) (since 64/8=8, 32/8=4).
    assert mask[0, 4, 8] == 1.0
    # Second center -> cell (col=12, row=12).
    assert mask[0, 12, 12] == 1.0
    # Heatmap peak should be ~1 at the center cells.
    assert hm[0, 4, 8] == pytest.approx(1.0, abs=1e-4)
    assert hm[0, 12, 12] == pytest.approx(1.0, abs=1e-4)
    # No spurious positives elsewhere.
    assert mask.sum() == 2.0


def test_offset_recovers_subcell_coordinate() -> None:
    # Center at (10.3, 18.7) with stride 8 -> cell (1, 2), offset (10.3/8 - 1, 18.7/8 - 2)
    centers = np.array([[10.3, 18.7]], dtype=np.float32)
    _, off, mask = build_targets(centers, image_size=64, output_stride=8, sigma=1.0)
    cx, cy = 10.3 / 8 - 1, 18.7 / 8 - 2
    iy, ix = 2, 1
    assert mask[0, iy, ix] == 1.0
    assert off[0, iy, ix].item() == pytest.approx(cx, abs=1e-4)
    assert off[1, iy, ix].item() == pytest.approx(cy, abs=1e-4)


def test_dataset_returns_consistent_shapes() -> None:
    cfg = MarkerDetectionConfig(image_size=128, markers_per_image=(2, 4))
    ds = SyntheticMarkerDataset(cfg, epoch_size=4, seed=0)
    sample = ds[0]
    assert sample["image"].shape == (3, 128, 128)
    H_out = 128 // cfg.output_stride
    assert sample["heatmap"].shape == (1, H_out, H_out)
    assert sample["offset"].shape == (2, H_out, H_out)
    assert sample["offset_mask"].shape == (1, H_out, H_out)
    # Centers must lie inside the image.
    centers = sample["centers"].numpy()
    assert centers.shape[1] == 2
    assert (centers >= 0).all()
    assert (centers < 128).all()


def test_collate_stacks_targets() -> None:
    cfg = MarkerDetectionConfig(image_size=128, markers_per_image=(1, 2))
    ds = SyntheticMarkerDataset(cfg, epoch_size=4, seed=0)
    batch = collate([ds[0], ds[1]])
    assert batch["image"].shape == (2, 3, 128, 128)
    assert batch["heatmap"].shape[0] == 2
    assert isinstance(batch["centers"], list) and len(batch["centers"]) == 2
