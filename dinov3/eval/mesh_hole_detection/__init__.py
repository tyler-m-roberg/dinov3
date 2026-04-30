# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Mesh-hole detection on before/after frames.

Two trained CenterNet-style heads (from
:mod:`dinov3.eval.marker_detection`) — one for the four corner crosshair
markers, one for holes — feed a registration + matching pipeline that
identifies the *new* hole(s) introduced between a "before" and an "after"
frame.

Public entry points:
    * :func:`find_new_holes` — offline before/after pair.
    * :class:`LiveHoleMonitor` — rolling-buffer state machine for a live feed.

The corner head is used to compute a 4-point homography that registers
the after-frame onto the before-frame. After registration the two hole
detection sets are matched by nearest neighbor; unmatched detections in
the after frame are reported as new holes.
"""

from dinov3.eval.mesh_hole_detection.config import MeshHoleDetectionConfig
from dinov3.eval.mesh_hole_detection.pipeline import (
    detect_corners,
    detect_holes,
    find_new_holes,
    match_detections,
)
from dinov3.eval.mesh_hole_detection.register import (
    compute_homography,
    order_corners,
    warp_points,
)

__all__ = [
    "MeshHoleDetectionConfig",
    "compute_homography",
    "detect_corners",
    "detect_holes",
    "find_new_holes",
    "match_detections",
    "order_corners",
    "warp_points",
]
