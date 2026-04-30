# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""CLI for the mesh-hole-detection pipeline.

Subcommands
-----------
* ``predict-pair``: detect new holes between a pair of before/after images.
* ``predict-video``: stream a video file through :class:`LiveHoleMonitor`
  and emit one event per confirmed new hole.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from dinov3.eval.marker_detection.inference import load_model_from_checkpoint
from dinov3.eval.mesh_hole_detection.config import MeshHoleDetectionConfig
from dinov3.eval.mesh_hole_detection.live import LiveHoleMonitor
from dinov3.eval.mesh_hole_detection.pipeline import find_new_holes


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--corner-ckpt", required=True, help="Checkpoint for the corner-marker head.")
    p.add_argument("--hole-ckpt", required=True, help="Checkpoint for the hole head.")
    p.add_argument("--corner-score-threshold", type=float, default=0.5)
    p.add_argument("--hole-score-threshold", type=float, default=0.3)
    p.add_argument("--long-side", type=int, default=0,
                   help="Resize long side to N px before inference (0 = use checkpoint default).")
    p.add_argument("--match-tolerance-px", type=float, default=5.0)
    p.add_argument("--refine", action="store_true", help="Sub-pixel refinement on each hole.")


def _make_cfg(args) -> MeshHoleDetectionConfig:
    return MeshHoleDetectionConfig(
        corner_score_threshold=args.corner_score_threshold,
        hole_score_threshold=args.hole_score_threshold,
        inference_long_side=args.long_side,
        match_tolerance_px=args.match_tolerance_px,
        refine=args.refine,
        persistence_frames=getattr(args, "persistence_frames", 3),
        baseline_window=getattr(args, "baseline_window", 5),
    )


def _load_models(corner_ckpt: str, hole_ckpt: str, device: torch.device):
    corner_model, _ = load_model_from_checkpoint(corner_ckpt, device=device)
    hole_model, _ = load_model_from_checkpoint(hole_ckpt, device=device)
    return corner_model, hole_model


def _cmd_predict_pair(args) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corner_model, hole_model = _load_models(args.corner_ckpt, args.hole_ckpt, device)
    cfg = _make_cfg(args)
    result = find_new_holes(
        before_image=args.before,
        after_image=args.after,
        corner_model=corner_model,
        hole_model=hole_model,
        cfg=cfg,
    )
    record = {
        "before_image": str(args.before),
        "after_image": str(args.after),
        "new_holes": [
            {"x": float(x), "y": float(y), "score": float(s)}
            for x, y, s in result.new_holes_xy.tolist()
        ],
        "before_corners": result.before_corners.tolist(),
        "after_corners": result.after_corners.tolist(),
        "homography_after_to_before": result.homography_after_to_before.tolist(),
        "n_before_holes": int(result.before_holes.shape[0]),
        "n_after_holes": int(result.after_holes.shape[0]),
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(record, f, indent=2)
    else:
        print(json.dumps(record, indent=2))
    if args.overlay:
        _save_pair_overlay(args.after, result.new_holes_xy, args.overlay)
    return 0


def _save_pair_overlay(image_path: str, new_holes_xy: np.ndarray, out_path: str) -> None:
    import cv2

    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(image_path)
    for x, y, _s in new_holes_xy.tolist():
        cv2.circle(img, (int(round(x)), int(round(y))), 8, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.circle(img, (int(round(x)), int(round(y))), 1, (0, 255, 255), -1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, img)


def _cmd_predict_video(args) -> int:
    import cv2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corner_model, hole_model = _load_models(args.corner_ckpt, args.hole_ckpt, device)
    cfg = _make_cfg(args)
    monitor = LiveHoleMonitor(corner_model, hole_model, cfg)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(args.video)

    events: List[dict] = []
    frame_idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        try:
            res = monitor.process(rgb, image_shape=rgb.shape[:2])
        except ValueError as e:
            logging.warning("Frame %d: skipped (%s)", frame_idx, e)
            frame_idx += 1
            continue
        for x, y, s in res.new_holes_xy.tolist():
            event = {
                "frame": frame_idx,
                "x": float(x),
                "y": float(y),
                "score": float(s),
            }
            events.append(event)
            logging.info("NEW HOLE @ frame %d: (%.2f, %.2f) score=%.3f",
                         frame_idx, x, y, s)
        frame_idx += 1

    cap.release()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"video": str(args.video), "events": events}, f, indent=2)
    else:
        print(json.dumps({"video": str(args.video), "events": events}, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        argv = ["--help"]

    parser = argparse.ArgumentParser(prog="dinov3.eval.mesh_hole_detection.run")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pair = sub.add_parser("predict-pair", help="detect new holes between two frames")
    _add_common_args(p_pair)
    p_pair.add_argument("--before", required=True, help="Path to the before-event image.")
    p_pair.add_argument("--after", required=True, help="Path to the after-event image.")
    p_pair.add_argument("--out", default=None, help="Output JSON path.")
    p_pair.add_argument("--overlay", default=None, help="Path to write a PNG overlay of new holes.")

    p_video = sub.add_parser("predict-video", help="stream a video through the live monitor")
    _add_common_args(p_video)
    p_video.add_argument("--video", required=True, help="Path to a video file readable by OpenCV.")
    p_video.add_argument("--out", default=None, help="Output JSON path of confirmed events.")
    p_video.add_argument("--persistence-frames", type=int, default=3)
    p_video.add_argument("--baseline-window", type=int, default=5)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if args.cmd == "predict-pair":
        return _cmd_predict_pair(args)
    if args.cmd == "predict-video":
        return _cmd_predict_video(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
