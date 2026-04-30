# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Rolling-buffer state machine for live-feed mesh-hole detection.

The :class:`LiveHoleMonitor` is fed one frame at a time. Internally it
maintains:

* a rolling buffer of recent baseline frames whose detections (registered
  into a canonical "first-frame" coordinate space) define the set of
  *known* holes;
* a short queue of recent candidate detections that are not yet in the
  baseline. A candidate must be matched (within the tolerance) in
  :attr:`MeshHoleDetectionConfig.persistence_frames` consecutive frames
  before being reported as a confirmed new hole.

Only confirmed new holes are returned to the caller. Once a hole has been
reported, it is added to the baseline so we don't keep re-firing on it.

This filters two main sources of false positives on outdoor footage:
heat-scintillation shimmer (transient — different cells fire each frame)
and dust crossing the field of view (transient — gone in a frame or two).
A real torn hole is persistent at the same registered location.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from dinov3.eval.marker_detection.models.wrapper import BackboneWithMarkerHead
from dinov3.eval.mesh_hole_detection.config import MeshHoleDetectionConfig
from dinov3.eval.mesh_hole_detection.pipeline import (
    detect_corners,
    detect_holes,
    match_detections,
)
from dinov3.eval.mesh_hole_detection.register import (
    compute_homography,
    warp_points,
)


@dataclass
class FrameResult:
    """Per-frame output from :meth:`LiveHoleMonitor.process`.

    ``new_holes_xy`` are the centers of holes that have just been *confirmed*
    (i.e. persisted long enough to clear the temporal filter), expressed in
    the original-pixel frame of the incoming image.
    """

    new_holes_xy: np.ndarray  # (K, 3) (x, y, score) in this frame's pixels
    n_corners: int
    n_holes: int
    is_baselined: bool  # True once the baseline window is full


@dataclass
class _Candidate:
    canon_xy: np.ndarray  # (2,) in canonical (first-frame) coords
    last_orig_xy: np.ndarray  # (3,) (x, y, score) in the most recent frame
    streak: int
    last_seen: int = field(default=0)


class LiveHoleMonitor:
    """Stateful monitor that consumes frames sequentially.

    Usage::

        monitor = LiveHoleMonitor(corner_model, hole_model, cfg)
        for frame in video:
            res = monitor.process(frame)
            for x, y, s in res.new_holes_xy:
                handle_event(frame_index, x, y, s)
    """

    def __init__(
        self,
        corner_model: BackboneWithMarkerHead,
        hole_model: BackboneWithMarkerHead,
        cfg: Optional[MeshHoleDetectionConfig] = None,
    ) -> None:
        self.corner_model = corner_model
        self.hole_model = hole_model
        self.cfg = cfg or MeshHoleDetectionConfig()
        # Canonical corner geometry is set on the first processed frame.
        self._canonical_corners: Optional[np.ndarray] = None
        # Baseline holes in canonical coords.
        self._baseline_xy: np.ndarray = np.zeros((0, 2), dtype=np.float32)
        # Per-frame detections in canonical coords during the baselining
        # phase. Kept as a list (one ndarray per frame) so we can build the
        # baseline by majority consensus once the window is full.
        self._baseline_buf: deque = deque(maxlen=max(1, self.cfg.baseline_window))
        # Candidates not yet confirmed.
        self._candidates: List[_Candidate] = []
        self._frame_idx = 0
        # Two-phase mode: while False, frames feed the baseline and no
        # events can fire. Flips to True the first time the window fills.
        self._baseline_locked: bool = False

    # ------------------------------------------------------------------
    # Properties (mostly for tests / introspection).
    # ------------------------------------------------------------------
    @property
    def baseline_full(self) -> bool:
        return self._baseline_locked

    @property
    def baseline_xy(self) -> np.ndarray:
        return self._baseline_xy.copy()

    @property
    def candidates_canon(self) -> np.ndarray:
        if not self._candidates:
            return np.zeros((0, 2), dtype=np.float32)
        return np.stack([c.canon_xy for c in self._candidates], axis=0)

    # ------------------------------------------------------------------
    # Internals.
    # ------------------------------------------------------------------
    def _build_baseline_from_buffer(self) -> None:
        """Build the initial baseline from the buffered baseline-window frames.

        A point is included if it appears in a majority of frames in the
        window (matched within tolerance). This is more stable than relying
        on a single frame, which may have transient false detections.

        Called once, when the buffer first reaches its capacity. After that,
        the baseline is only modified by appending confirmed new holes.
        """
        all_pts = list(self._baseline_buf)
        if not all_pts:
            self._baseline_xy = np.zeros((0, 2), dtype=np.float32)
            return
        # Use the most recent frame's detections as candidate baseline points,
        # then keep those that have matches in a majority of the window.
        latest = all_pts[-1]
        if latest.shape[0] == 0:
            self._baseline_xy = np.zeros((0, 2), dtype=np.float32)
            return
        kept: List[np.ndarray] = []
        majority = max(1, (len(all_pts) + 1) // 2)
        for p in latest:
            count = 0
            for frame_pts in all_pts:
                if frame_pts.shape[0] == 0:
                    continue
                d = np.linalg.norm(frame_pts - p[None, :], axis=1)
                if (d < self.cfg.match_tolerance_px).any():
                    count += 1
            if count >= majority:
                kept.append(p)
        self._baseline_xy = (
            np.stack(kept, axis=0).astype(np.float32)
            if kept
            else np.zeros((0, 2), dtype=np.float32)
        )

    # ------------------------------------------------------------------
    # Main entry point.
    # ------------------------------------------------------------------
    def process(self, image, image_shape: Optional[Tuple[int, int]] = None) -> FrameResult:
        """Process one frame.

        Args:
            image: file path or HWC ``uint8`` array.
            image_shape: required for array inputs.

        Returns:
            :class:`FrameResult`. ``new_holes_xy`` is non-empty exactly when
            one or more candidates have just cleared the persistence filter.
        """
        if image_shape is None and isinstance(image, np.ndarray):
            image_shape = image.shape[:2]

        corners = detect_corners(self.corner_model, image, image_shape, self.cfg)
        holes = detect_holes(self.hole_model, image, self.cfg)
        self._frame_idx += 1

        # Establish the canonical frame on the very first call.
        if self._canonical_corners is None:
            self._canonical_corners = corners.copy()
            H = np.eye(3, dtype=np.float64)
        else:
            H = compute_homography(corners, self._canonical_corners)

        if holes.size:
            holes_canon = warp_points(holes[:, :2], H)
        else:
            holes_canon = np.zeros((0, 2), dtype=np.float32)

        # Phase 1: still building the baseline. Don't fire any events.
        if not self._baseline_locked:
            self._baseline_buf.append(holes_canon.copy())
            if len(self._baseline_buf) >= self._baseline_buf.maxlen:
                self._build_baseline_from_buffer()
                self._baseline_locked = True
            return FrameResult(
                new_holes_xy=np.zeros((0, 3), dtype=np.float32),
                n_corners=int(corners.shape[0]),
                n_holes=int(holes.shape[0]),
                is_baselined=False,
            )

        # Phase 2: baseline is locked. Match against it and run the
        # persistence filter for novel detections.
        _matches, _ub, unmatched_a = match_detections(
            self._baseline_xy, holes_canon, self.cfg.match_tolerance_px
        )

        # Update / extend candidates with the unmatched detections.
        unmatched_canon = holes_canon[unmatched_a] if unmatched_a else np.zeros((0, 2), dtype=np.float32)
        unmatched_orig = holes[unmatched_a] if unmatched_a else np.zeros((0, 3), dtype=np.float32)

        new_candidates: List[_Candidate] = []
        confirmed: List[_Candidate] = []
        used_existing = set()
        for k in range(unmatched_canon.shape[0]):
            p_canon = unmatched_canon[k]
            p_orig = unmatched_orig[k]
            # Find an existing candidate this matches.
            best_i = -1
            best_d = self.cfg.match_tolerance_px
            for i, c in enumerate(self._candidates):
                if i in used_existing:
                    continue
                d = float(np.linalg.norm(c.canon_xy - p_canon))
                if d < best_d:
                    best_d = d
                    best_i = i
            if best_i >= 0:
                c = self._candidates[best_i]
                # Smooth the canonical position with a running average so
                # registration noise doesn't accumulate.
                c.canon_xy = 0.5 * c.canon_xy + 0.5 * p_canon
                c.last_orig_xy = p_orig
                c.streak += 1
                c.last_seen = self._frame_idx
                used_existing.add(best_i)
                if c.streak >= self.cfg.persistence_frames:
                    confirmed.append(c)
                else:
                    new_candidates.append(c)
            else:
                new_candidates.append(
                    _Candidate(
                        canon_xy=p_canon.astype(np.float32),
                        last_orig_xy=p_orig.astype(np.float32),
                        streak=1,
                        last_seen=self._frame_idx,
                    )
                )

        # Carry forward candidates that didn't appear this frame, but only
        # for one missed frame (otherwise scintillation could keep them alive
        # forever). A candidate is dropped if it goes unseen for >1 frame.
        for i, c in enumerate(self._candidates):
            if i in used_existing:
                continue
            if self._frame_idx - c.last_seen <= 1:
                new_candidates.append(c)

        self._candidates = new_candidates

        # Promote confirmed candidates into the baseline so we don't re-fire.
        if confirmed:
            new_baseline_pts = np.stack([c.canon_xy for c in confirmed], axis=0)
            self._baseline_xy = np.concatenate(
                [self._baseline_xy, new_baseline_pts], axis=0
            ).astype(np.float32)

        new_xy = (
            np.stack([c.last_orig_xy for c in confirmed], axis=0).astype(np.float32)
            if confirmed
            else np.zeros((0, 3), dtype=np.float32)
        )
        return FrameResult(
            new_holes_xy=new_xy,
            n_corners=int(corners.shape[0]),
            n_holes=int(holes.shape[0]),
            is_baselined=self.baseline_full,
        )
