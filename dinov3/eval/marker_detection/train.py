# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Single-process training entry point for the marker-detection head.

This loop is intentionally lightweight: it follows the AdamW + cosine schedule
pattern from ``dinov3/eval/linear.py`` but does not assume distributed
training. For multi-GPU, wrap ``model.head`` in DDP externally — the backbone
is frozen and runs in eval mode so it does not need to be replicated for
gradient sync.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from typing import Optional

import torch
from torch.utils.data import DataLoader

from dinov3.eval.marker_detection.config import MarkerDetectionConfig
from dinov3.eval.marker_detection.data.dataset import SyntheticMarkerDataset, collate
from dinov3.eval.marker_detection.decode import decode_heatmap
from dinov3.eval.marker_detection.loss import MarkerDetectionLoss
from dinov3.eval.marker_detection.models.wrapper import BackboneWithMarkerHead

logger = logging.getLogger("dinov3.marker_detection.train")


def cosine_lr(step: int, max_steps: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    t = (step - warmup) / max(1, max_steps - warmup)
    return 0.5 * base_lr * (1 + math.cos(math.pi * t))


def _move_targets(batch: dict, device: torch.device) -> dict:
    return {
        "heatmap": batch["heatmap"].to(device, non_blocking=True),
        "offset": batch["offset"].to(device, non_blocking=True),
        "offset_mask": batch["offset_mask"].to(device, non_blocking=True),
    }


@torch.no_grad()
def evaluate_step(
    model: BackboneWithMarkerHead,
    val_loader: DataLoader,
    device: torch.device,
    cfg: MarkerDetectionConfig,
    max_batches: int = 8,
) -> dict:
    model.head.eval()
    total_match = 0
    total_gt = 0
    total_err = 0.0
    total_pred = 0
    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        images = batch["image"].to(device, non_blocking=True)
        preds = model(images)
        dets = decode_heatmap(
            preds["heatmap_logits"],
            preds["offset_logits"],
            output_stride=cfg.output_stride,
            score_threshold=cfg.score_threshold,
            top_k=cfg.top_k,
            nms_kernel=cfg.nms_kernel,
        )
        for b, gts in enumerate(batch["centers"]):
            if gts.numel() == 0 or dets[b].numel() == 0:
                total_gt += int(gts.shape[0])
                continue
            gt = gts.to(device)
            dt = dets[b][:, :2]
            d2 = ((gt[:, None, :] - dt[None, :, :]) ** 2).sum(-1).sqrt()
            min_dist, _ = d2.min(dim=1)
            match = (min_dist < cfg.target_sigma * cfg.output_stride).float()
            total_match += int(match.sum().item())
            total_gt += int(gt.shape[0])
            total_err += float((match * min_dist).sum().item())
            total_pred += int(dt.shape[0])
    model.head.train()
    recall = total_match / max(1, total_gt)
    mean_err = total_err / max(1, total_match)
    return {
        "val_recall": recall,
        "val_mean_err_px": mean_err,
        "val_n_gt": total_gt,
        "val_n_pred": total_pred,
    }


def train(cfg: MarkerDetectionConfig, output_dir: str, resume: Optional[str] = None) -> str:
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)

    model = BackboneWithMarkerHead(cfg).to(device)
    criterion = MarkerDetectionLoss(
        focal_alpha=cfg.focal_alpha,
        focal_beta=cfg.focal_beta,
        offset_weight=cfg.offset_loss_weight,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    train_dataset = SyntheticMarkerDataset(cfg, epoch_size=10_000, seed=cfg.seed)
    val_dataset = SyntheticMarkerDataset(
        cfg, epoch_size=64, seed=cfg.seed + 1_000_003
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        shuffle=True,
        drop_last=True,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        num_workers=min(cfg.num_workers, 2),
        shuffle=False,
        collate_fn=collate,
    )

    start_step = 0
    if resume and os.path.isfile(resume):
        ckpt = torch.load(resume, map_location=device)
        model.head.load_state_dict(ckpt["head"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        logger.info("Resumed from %s at step %d", resume, start_step)

    model.head.train()
    train_iter = iter(train_loader)
    metrics_path = os.path.join(output_dir, "metrics.jsonl")
    last_ckpt_path = os.path.join(output_dir, "checkpoint_last.pt")

    t0 = time.time()
    for step in range(start_step, cfg.iters):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        lr = cosine_lr(step, cfg.iters, cfg.lr, cfg.warmup_iters)
        for g in optimizer.param_groups:
            g["lr"] = lr

        images = batch["image"].to(device, non_blocking=True)
        targets = _move_targets(batch, device)
        preds = model(images)
        loss_dict = criterion(preds, targets)
        loss = loss_dict["loss"]

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        optimizer.step()

        if step % cfg.log_every == 0:
            elapsed = time.time() - t0
            log_line = {
                "step": step,
                "lr": lr,
                "loss": float(loss.item()),
                "loss_heatmap": float(loss_dict["heatmap"].item()),
                "loss_offset": float(loss_dict["offset"].item()),
                "elapsed_s": elapsed,
            }
            with open(metrics_path, "a") as f:
                f.write(json.dumps(log_line) + "\n")
            logger.info(
                "step %d  lr %.4g  loss %.4f  hm %.4f  off %.4f",
                step, lr, log_line["loss"], log_line["loss_heatmap"], log_line["loss_offset"],
            )

        if cfg.val_every and step > 0 and step % cfg.val_every == 0:
            val_metrics = evaluate_step(model, val_loader, device, cfg)
            with open(metrics_path, "a") as f:
                f.write(json.dumps({"step": step, **val_metrics}) + "\n")
            logger.info("step %d  val %s", step, val_metrics)

        if cfg.save_every and step > 0 and step % cfg.save_every == 0:
            torch.save(
                {
                    "step": step,
                    "head": model.head.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg.__dict__,
                },
                last_ckpt_path,
            )

    torch.save(
        {
            "step": cfg.iters,
            "head": model.head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": cfg.__dict__,
        },
        last_ckpt_path,
    )
    return last_ckpt_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train DINOv3 marker-detection head")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--backbone", default="dinov3_vitb16")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--background-dir", default="")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--iters", type=int, default=30000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--primitives",
        default=None,
        help=(
            "Comma-separated list of marker primitives to render. "
            "Defaults to the full primitive set in MarkerDetectionConfig. "
            "Use e.g. '--primitives hole' to train a hole-only detector, "
            "or '--primitives plus,cross' for corner-marker-only training."
        ),
    )
    parser.add_argument(
        "--marker-size-min",
        type=int,
        default=None,
        help="Override the lower bound of marker_size_px (in pixels).",
    )
    parser.add_argument(
        "--marker-size-max",
        type=int,
        default=None,
        help="Override the upper bound of marker_size_px (in pixels).",
    )
    parser.add_argument(
        "--markers-per-image-min",
        type=int,
        default=None,
        help="Override the lower bound of markers_per_image.",
    )
    parser.add_argument(
        "--markers-per-image-max",
        type=int,
        default=None,
        help="Override the upper bound of markers_per_image.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    cfg_kwargs = dict(
        backbone_name=args.backbone,
        backbone_pretrained=not args.no_pretrained,
        background_dir=args.background_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        iters=args.iters,
        lr=args.lr,
        num_workers=args.num_workers,
    )
    if args.primitives is not None:
        prims = [p.strip() for p in args.primitives.split(",") if p.strip()]
        from dinov3.eval.marker_detection.data.synth import PRIMITIVES
        unknown = [p for p in prims if p not in PRIMITIVES]
        if unknown:
            raise SystemExit(
                f"Unknown primitive(s): {unknown}. Known: {sorted(PRIMITIVES)}"
            )
        cfg_kwargs["primitive_types"] = prims
    default_cfg = MarkerDetectionConfig()
    size_min = args.marker_size_min if args.marker_size_min is not None else default_cfg.marker_size_px[0]
    size_max = args.marker_size_max if args.marker_size_max is not None else default_cfg.marker_size_px[1]
    cfg_kwargs["marker_size_px"] = (size_min, size_max)
    n_min = args.markers_per_image_min if args.markers_per_image_min is not None else default_cfg.markers_per_image[0]
    n_max = args.markers_per_image_max if args.markers_per_image_max is not None else default_cfg.markers_per_image[1]
    cfg_kwargs["markers_per_image"] = (n_min, n_max)
    cfg = MarkerDetectionConfig(**cfg_kwargs)
    ckpt = train(cfg, args.output_dir, resume=args.resume)
    print(f"Saved checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
