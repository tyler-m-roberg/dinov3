# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Glue between a frozen DINOv3 backbone and the marker-detection head."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

from dinov3.eval.marker_detection.config import MarkerDetectionConfig
from dinov3.eval.marker_detection.models.head import MarkerCenterHead


def build_backbone_feature_extractor(
    cfg: MarkerDetectionConfig,
) -> Tuple[nn.Module, int]:
    """Load a DINOv3 backbone via torch.hub.

    Returns ``(model, embed_dim)``. The backbone is set to ``eval()`` and its
    parameters are frozen. The embed dim is read off the loaded model.
    """
    import dinov3.hub.backbones as backbones

    factory = getattr(backbones, cfg.backbone_name, None)
    if factory is None:
        raise ValueError(
            f"Unknown backbone {cfg.backbone_name!r}. "
            f"Expected one of: dinov3_vits16, dinov3_vitb16, dinov3_vitl16, ..."
        )
    model = factory(pretrained=cfg.backbone_pretrained)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    embed_dim = int(getattr(model, "embed_dim", cfg.embed_dim))
    return model, embed_dim


class BackboneWithMarkerHead(nn.Module):
    """Frozen DINOv3 backbone + trainable marker-detection head."""

    def __init__(self, cfg: MarkerDetectionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone, embed_dim = build_backbone_feature_extractor(cfg)
        upsample_factor = max(1, cfg.patch_size // cfg.output_stride)
        self.head = MarkerCenterHead(
            in_channels_per_layer=embed_dim,
            n_last_blocks=cfg.n_last_blocks,
            head_channels=cfg.head_channels,
            upsample_factor=upsample_factor,
        )
        self._embed_dim = embed_dim

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def extract_features(self, images: torch.Tensor) -> List[torch.Tensor]:
        # The backbone is frozen; gradients flow only through the head.
        with torch.no_grad():
            features = self.backbone.get_intermediate_layers(
                images,
                n=self.cfg.n_last_blocks,
                reshape=True,
                return_class_token=False,
                norm=True,
            )
        # ``get_intermediate_layers`` returns a tuple of tensors; convert to a list.
        return [f.detach() for f in features]

    def forward(self, images: torch.Tensor) -> dict:
        features = self.extract_features(images)
        return self.head(features)

    def trainable_parameters(self):
        return self.head.parameters()
