# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""CLI for the DINOv3 marker-detection pipeline.

Subcommands
-----------
* ``train``: train the head on synthetic data.
* ``predict``: run inference on a single image, write a JSON of detections,
  and optionally save an overlay PNG.
* ``predict-dir``: run inference on every image in a directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List

import torch

from dinov3.eval.marker_detection.config import MarkerDetectionConfig
from dinov3.eval.marker_detection.inference import (
    detect_markers,
    load_model_from_checkpoint,
    overlay_detections,
)
from dinov3.eval.marker_detection.train import main as train_main


def _detections_to_records(dets: torch.Tensor) -> List[dict]:
    out = []
    for x, y, s in dets.tolist():
        out.append({"x": float(x), "y": float(y), "score": float(s)})
    return out


def _cmd_predict(args) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_checkpoint(args.ckpt, device=device)
    cfg.score_threshold = args.score_threshold
    cfg.top_k = args.top_k
    if args.long_side:
        cfg.inference_long_side = args.long_side
    dets = detect_markers(model, args.image, cfg=cfg)
    if args.refine:
        from dinov3.eval.marker_detection.data.dataset import load_image_for_inference
        from dinov3.eval.marker_detection.decode import rescale_detections
        from dinov3.eval.marker_detection.refine import refine_detections

        tensor, (orig_h, orig_w), scale = load_image_for_inference(
            args.image, long_side=cfg.inference_long_side, patch_size=cfg.patch_size
        )
        # Refine wants detections in *working* pixels.
        working_dets = dets.clone()
        working_dets[:, 0] *= scale
        working_dets[:, 1] *= scale
        working_dets = refine_detections(model, tensor, working_dets, cfg=cfg)
        dets = rescale_detections(working_dets.cpu(), scale)
    records = _detections_to_records(dets)
    out = {"image": str(args.image), "detections": records}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
    else:
        print(json.dumps(out, indent=2))
    if args.overlay:
        overlay_detections(args.image, dets, args.overlay)
    return 0


def _cmd_predict_dir(args) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_checkpoint(args.ckpt, device=device)
    cfg.score_threshold = args.score_threshold
    cfg.top_k = args.top_k
    if args.long_side:
        cfg.inference_long_side = args.long_side
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in exts)
    summary = []
    for p in paths:
        dets = detect_markers(model, str(p), cfg=cfg)
        records = _detections_to_records(dets)
        json_out = out_dir / (p.stem + ".json")
        with open(json_out, "w") as f:
            json.dump({"image": str(p), "detections": records}, f, indent=2)
        if args.overlay:
            overlay_detections(str(p), dets, str(out_dir / (p.stem + "_overlay.png")))
        summary.append({"image": str(p), "n_detections": len(records)})
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return 0


def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        argv = ["--help"]
    # Subcommand "train" forwards its raw args to train.main so that train
    # can own its own argparse without colliding with the top-level parser.
    if argv and argv[0] == "train":
        train_main(argv[1:])
        return 0

    parser = argparse.ArgumentParser(prog="dinov3.eval.marker_detection.run")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("train", help="train the marker-detection head (see --help on the subcommand)")

    p_predict = sub.add_parser("predict", help="run inference on a single image")
    p_predict.add_argument("--ckpt", required=True)
    p_predict.add_argument("--image", required=True)
    p_predict.add_argument("--out", default=None)
    p_predict.add_argument("--overlay", default=None)
    p_predict.add_argument("--score-threshold", type=float, default=0.3)
    p_predict.add_argument("--top-k", type=int, default=500)
    p_predict.add_argument("--long-side", type=int, default=None)
    p_predict.add_argument("--refine", action="store_true")

    p_predir = sub.add_parser("predict-dir", help="run inference on every image in a directory")
    p_predir.add_argument("--ckpt", required=True)
    p_predir.add_argument("--input-dir", required=True)
    p_predir.add_argument("--output-dir", required=True)
    p_predir.add_argument("--overlay", action="store_true")
    p_predir.add_argument("--score-threshold", type=float, default=0.3)
    p_predir.add_argument("--top-k", type=int, default=500)
    p_predir.add_argument("--long-side", type=int, default=None)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if args.cmd == "predict":
        return _cmd_predict(args)
    if args.cmd == "predict-dir":
        return _cmd_predict_dir(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
