# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from dataclasses import dataclass


@dataclass
class MeshHoleDetectionConfig:
    # ---- Detection thresholds (override the per-checkpoint defaults) ----
    corner_score_threshold: float = 0.5
    corner_top_k: int = 16  # keep a few extras then pick the 4 best by score+geometry
    hole_score_threshold: float = 0.3
    hole_top_k: int = 500

    # ---- Inference resolution ----
    # Long side (in pixels) the input is resized to before forwarding through
    # each head. Use the same value for both frames in a pair so coordinates
    # are comparable. If 0, the per-checkpoint default is used.
    inference_long_side: int = 0

    # ---- Matching ----
    # Maximum L2 distance (in original-pixel units of the *before* frame)
    # between matched before/after detections. Detections in `after` with no
    # match within this radius are reported as new holes.
    match_tolerance_px: float = 5.0

    # ---- Sub-pixel refinement ----
    # Pass-2 refinement on a 2x ROI through the same backbone+head. Costs
    # ~one extra forward per detection; turn off for live.
    refine: bool = False

    # ---- Live-feed temporal filter ----
    # A candidate new hole must be matched in `persistence_frames` consecutive
    # `after` frames (within `match_tolerance_px`) before being reported.
    # This filters scintillation, dust, and transient registration glitches.
    persistence_frames: int = 3
    # Number of recent baseline frames whose detections are merged to form
    # the "before" baseline.
    baseline_window: int = 5
