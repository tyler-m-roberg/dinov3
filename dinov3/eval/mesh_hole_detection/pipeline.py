# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Before/after mesh-hole detection pipeline.

The pipeline is structured as four orthogonal pieces:

* :func:`detect_corners` — wraps the corner-marker head, returns the four
  ordered crosshair centers in original-image pixels.
* :func:`detect_holes` — wraps the hole head, returns ``(N, 3)`` of
  ``(x, y, score)`` in original-image pixels.
* :func:`match_detections` — 1-to-1 nearest-neighbor matching between two
  detection sets within a tolerance radius.
* :func:`find_new_holes` — orchestrator that registers ``after`` onto the
  ``before`` frame and returns unmatched ``after`` detections.

Holes that were already present in the *before* frame and survive
registration into the *after* frame are matched and discarded; only newly
appearing holes are returned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import torch

from dinov3.eval.marker_detection.config import MarkerDetectionConfig
from dinov3.eval.marker_detection.data.dataset import load_image_for_inference
from dinov3.eval.marker_detection.decode import rescale_detections
from dinov3.eval.marker_detection.inference import detect_markers
from dinov3.eval.marker_detection.models.wrapper import BackboneWithMarkerHead
from dinov3.eval.marker_detection.refine import refine_detections
from dinov3.eval.mesh_hole_detection.config import MeshHoleDetectionConfig
from dinov3.eval.mesh_hole_detection.register import (
    compute_homography,
    select_four_corners,
    warp_points,
)


def _apply_overrides(
    base_cfg: MarkerDetectionConfig,
    *,
    score_threshold: Optional[float] = None,
    top_k: Optional[int] = None,
    long_side: Optional[int] = None,
) -> MarkerDetectionConfig:
    """Return a shallow copy of ``base_cfg`` with the given fields overridden."""
    cfg = MarkerDetectionConfig(**base_cfg.__dict__)
    if score_threshold is not None:
        cfg.score_threshold = float(score_threshold)
    if top_k is not None:
        cfg.top_k = int(top_k)
    if long_side is not None and long_side > 0:
        cfg.inference_long_side = int(long_side)
    return cfg


def detect_corners(
    model: BackboneWithMarkerHead,
    image: Union[str, torch.Tensor, np.ndarray],
    image_shape: Optional[Tuple[int, int]] = None,
    cfg: Optional[MeshHoleDetectionConfig] = None,
) -> np.ndarray:
    """Run the corner head and return the four ordered corner centers.

    Args:
        model: trained corner-marker head.
        image: file path, RGB ``(3, H, W)`` tensor, or HWC ``uint8`` array.
        image_shape: ``(H, W)`` of the original image; required when
            ``image`` is a tensor or numpy array.
        cfg: pipeline config; only the corner-related fields are read.

    Returns:
        ``(4, 2)`` array of ``(x, y)`` corners in original-image pixels,
        ordered TL, TR, BR, BL.
    """
    if cfg is None:
        cfg = MeshHoleDetectionConfig()
    base_cfg = model.cfg
    inf_cfg = _apply_overrides(
        base_cfg,
        score_threshold=cfg.corner_score_threshold,
        top_k=cfg.corner_top_k,
        long_side=cfg.inference_long_side or None,
    )
    dets = detect_markers(model, image, cfg=inf_cfg)  # (N, 3)
    if image_shape is None:
        if not isinstance(image, str):
            raise ValueError("image_shape must be provided for non-path inputs")
        # detect_markers returned coords in original-pixel frame; need shape.
        import cv2

        img_bgr = cv2.imread(image, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(image)
        image_shape = (img_bgr.shape[0], img_bgr.shape[1])
    return select_four_corners(dets.numpy(), image_shape)


def detect_holes(
    model: BackboneWithMarkerHead,
    image: Union[str, torch.Tensor, np.ndarray],
    cfg: Optional[MeshHoleDetectionConfig] = None,
) -> np.ndarray:
    """Run the hole head and return ``(N, 3)`` ``(x, y, score)`` detections.

    When ``cfg.refine`` is true, each detection is refined on a 2× ROI for
    sub-pixel accuracy. Refinement requires a path or tensor input.
    """
    if cfg is None:
        cfg = MeshHoleDetectionConfig()
    base_cfg = model.cfg
    inf_cfg = _apply_overrides(
        base_cfg,
        score_threshold=cfg.hole_score_threshold,
        top_k=cfg.hole_top_k,
        long_side=cfg.inference_long_side or None,
    )
    dets = detect_markers(model, image, cfg=inf_cfg)  # (N, 3) in original pixels
    if cfg.refine and isinstance(image, str) and dets.numel() > 0:
        tensor, _, scale = load_image_for_inference(
            image,
            long_side=inf_cfg.inference_long_side,
            patch_size=inf_cfg.patch_size,
        )
        working = dets.clone()
        working[:, 0] *= scale
        working[:, 1] *= scale
        working = refine_detections(model, tensor, working, cfg=inf_cfg)
        dets = rescale_detections(working.cpu(), scale)
    return dets.detach().cpu().numpy()


def match_detections(
    before_xy: np.ndarray,
    after_xy: np.ndarray,
    tolerance_px: float,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Greedy 1-to-1 nearest-neighbor matching by ascending distance.

    Args:
        before_xy: ``(M, 2)`` ``(x, y)``.
        after_xy: ``(N, 2)`` ``(x, y)``.
        tolerance_px: maximum L2 distance for a valid match.

    Returns:
        Tuple ``(matches, unmatched_before, unmatched_after)`` where
        ``matches`` is a list of ``(i_before, j_after)`` index pairs.
    """
    bef = np.asarray(before_xy, dtype=np.float32).reshape(-1, 2)
    aft = np.asarray(after_xy, dtype=np.float32).reshape(-1, 2)
    M, N = bef.shape[0], aft.shape[0]
    if M == 0 or N == 0:
        return [], list(range(M)), list(range(N))
    diff = bef[:, None, :] - aft[None, :, :]
    dist = np.sqrt((diff * diff).sum(axis=-1))  # (M, N)
    # Greedy: at each step pick the globally smallest valid distance, then
    # remove that row and column from consideration.
    used_b = np.zeros(M, dtype=bool)
    used_a = np.zeros(N, dtype=bool)
    matches: List[Tuple[int, int]] = []
    flat_idx = np.argsort(dist, axis=None, kind="stable")
    for k in flat_idx:
        i = int(k // N)
        j = int(k % N)
        if used_b[i] or used_a[j]:
            continue
        if dist[i, j] > tolerance_px:
            break
        matches.append((i, j))
        used_b[i] = True
        used_a[j] = True
        if used_b.all() or used_a.all():
            break
    unmatched_b = [i for i in range(M) if not used_b[i]]
    unmatched_a = [j for j in range(N) if not used_a[j]]
    return matches, unmatched_b, unmatched_a


@dataclass
class PairResult:
    new_holes_xy: np.ndarray  # (K, 3) (x, y, score) in *after* original pixels
    new_holes_before_frame_xy: np.ndarray  # (K, 2) same points warped into before-frame coords
    homography_after_to_before: np.ndarray  # (3, 3)
    before_corners: np.ndarray  # (4, 2)
    after_corners: np.ndarray  # (4, 2)
    before_holes: np.ndarray  # (M, 3)
    after_holes: np.ndarray  # (N, 3)


def find_new_holes(
    before_image: Union[str, np.ndarray],
    after_image: Union[str, np.ndarray],
    corner_model: BackboneWithMarkerHead,
    hole_model: BackboneWithMarkerHead,
    cfg: Optional[MeshHoleDetectionConfig] = None,
    image_shape: Optional[Tuple[int, int]] = None,
) -> PairResult:
    """Detect holes in both frames, register, and return the new ones.

    Coordinates of new holes are reported in **the after-image's original
    pixel frame** (i.e. directly usable to draw on the input video frame).

    Args:
        before_image: path or HWC ``uint8`` image.
        after_image:  path or HWC ``uint8`` image.
        corner_model: trained corner-marker head.
        hole_model: trained hole head.
        cfg: pipeline config (matching tolerance, thresholds, refinement).
        image_shape: ``(H, W)``. Required when inputs are arrays; auto-detected
            from disk for path inputs.
    """
    if cfg is None:
        cfg = MeshHoleDetectionConfig()
    # Resolve image_shape for each input.
    before_shape = image_shape
    after_shape = image_shape
    if before_shape is None and isinstance(before_image, np.ndarray):
        before_shape = before_image.shape[:2]
    if after_shape is None and isinstance(after_image, np.ndarray):
        after_shape = after_image.shape[:2]

    before_corners = detect_corners(corner_model, before_image, before_shape, cfg)
    after_corners = detect_corners(corner_model, after_image, after_shape, cfg)
    before_holes = detect_holes(hole_model, before_image, cfg)
    after_holes = detect_holes(hole_model, after_image, cfg)

    # Homography mapping after → before so that we can compare holes in a
    # common coordinate frame. We choose this direction (rather than warping
    # the image) because we only need to warp 2-D points and that's exact.
    H_after_to_before = compute_homography(after_corners, before_corners)

    after_in_before = warp_points(after_holes[:, :2], H_after_to_before) if after_holes.size else np.zeros((0, 2), dtype=np.float32)
    matches, _unmatched_b, unmatched_a = match_detections(
        before_holes[:, :2] if before_holes.size else np.zeros((0, 2), dtype=np.float32),
        after_in_before,
        tolerance_px=cfg.match_tolerance_px,
    )
    if unmatched_a:
        new_holes_xy = after_holes[unmatched_a]
        new_in_before = after_in_before[unmatched_a]
    else:
        new_holes_xy = np.zeros((0, 3), dtype=np.float32)
        new_in_before = np.zeros((0, 2), dtype=np.float32)
    return PairResult(
        new_holes_xy=new_holes_xy.astype(np.float32),
        new_holes_before_frame_xy=new_in_before.astype(np.float32),
        homography_after_to_before=H_after_to_before,
        before_corners=before_corners,
        after_corners=after_corners,
        before_holes=before_holes,
        after_holes=after_holes,
    )
