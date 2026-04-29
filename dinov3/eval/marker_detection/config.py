# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class MarkerDetectionConfig:
    # ---- Backbone ----
    backbone_name: str = "dinov3_vitb16"
    backbone_pretrained: bool = True
    # Number of last ViT blocks whose patch tokens are concatenated for the head.
    n_last_blocks: int = 4
    # Patch size of the backbone (DINOv3 ViTs use 16).
    patch_size: int = 16
    # Embedding dim per layer (vitb=768, vits=384, vitl=1024). Resolved at build time.
    embed_dim: int = 768

    # ---- Head ----
    # Hidden channels in the head's conv neck.
    head_channels: int = 256
    # Output stride of the head: 8 means a 2x bilinear upsample after the patch grid (which is at stride 16).
    output_stride: int = 8

    # ---- Targets / loss ----
    # Standard deviation (in output-stride pixels) of the Gaussian peak placed at each ground-truth center.
    target_sigma: float = 1.5
    # Focal-loss alpha / beta from CornerNet/CenterNet.
    focal_alpha: float = 2.0
    focal_beta: float = 4.0
    # Weight on the offset L1 loss.
    offset_loss_weight: float = 1.0

    # ---- Training ----
    image_size: int = 512
    batch_size: int = 32
    num_workers: int = 4
    iters: int = 30000
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    warmup_iters: int = 500
    log_every: int = 50
    val_every: int = 2000
    save_every: int = 2000
    seed: int = 0

    # ---- Synthetic data ----
    markers_per_image: Tuple[int, int] = (1, 30)
    marker_size_px: Tuple[int, int] = (8, 80)
    background_dir: str = ""  # If empty, only synthetic noise/gradient backgrounds are used.
    primitive_types: List[str] = field(
        default_factory=lambda: [
            "plus",
            "cross",
            "asterisk",
            "quadrant",
            "concentric",
            "disk",
            "ring",
        ]
    )

    # ---- Inference ----
    # NMS kernel size (in output-stride cells). 3 is standard CenterNet.
    nms_kernel: int = 3
    # Detection score threshold.
    score_threshold: float = 0.3
    # Top-K detections per image after NMS.
    top_k: int = 500
    # Resize the input so its long side matches this before forwarding.
    inference_long_side: int = 1024
