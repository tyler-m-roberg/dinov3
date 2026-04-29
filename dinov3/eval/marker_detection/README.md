# DINOv3 Marker Detection

A pipeline for detecting the **center pixel** of calibration markers — crossed
(`+`, `×`), quadrant-symmetry photogrammetry targets, concentric circles, and
similar — built on top of frozen DINOv3 patch features.

The design follows a CenterNet-style head over the DINOv3 ViT backbone:

```
image  ─►  DINOv3 ViT (frozen)  ─►  patch features (B, D, H/16, W/16)
                                              │
                                              ▼
                              concat last 4 blocks
                              + 2× ConvGN-GELU
                              + 2× bilinear up
                                              │
              ┌──────────────────────────────┴──────────────────────────────┐
              ▼                                                             ▼
   heatmap (B, 1, H/8, W/8)                                  offset (B, 2, H/8, W/8)
   sigmoid  →  marker presence                               sigmoid  →  sub-cell (dx, dy)
```

Decoding each peak: ``x = (col + dx) · 8``, ``y = (row + dy) · 8``.

## Installation

The module lives inside the existing `dinov3` package; no extra install is
required. Additional Python deps used here that are already in
`requirements.txt`: `torch`, `torchvision`, `numpy`, `opencv-python`,
`Pillow`. (If `cv2` is missing, install with `pip install opencv-python`.)

## Training (synthetic data)

```bash
python -m dinov3.eval.marker_detection.run train \
    --output-dir /tmp/marker_run \
    --backbone dinov3_vitb16 \
    --background-dir /path/to/background_images \
    --image-size 512 \
    --batch-size 32 \
    --iters 30000
```

The trainer renders markers procedurally on every step, so no labeled dataset
is needed. If `--background-dir` is empty, procedural noise/gradient
backgrounds are used. A few thousand natural images (e.g. an ImageNet sample)
significantly improve robustness on real photos.

The backbone is fully frozen; only the head is trained. A 30k-iter run on a
single 24 GB GPU completes in a few hours.

Smoke test (no GPU, no pretrained weights):

```bash
python -m dinov3.eval.marker_detection.run train \
    --output-dir /tmp/marker_smoke \
    --no-pretrained \
    --image-size 128 \
    --batch-size 2 \
    --num-workers 0 \
    --iters 50
```

## Inference

Single image:

```bash
python -m dinov3.eval.marker_detection.run predict \
    --ckpt /tmp/marker_run/checkpoint_last.pt \
    --image my_target.png \
    --out detections.json \
    --overlay overlay.png
```

Whole directory:

```bash
python -m dinov3.eval.marker_detection.run predict-dir \
    --ckpt /tmp/marker_run/checkpoint_last.pt \
    --input-dir ./images \
    --output-dir ./detections \
    --overlay
```

Both commands write JSON files of the form

```json
{
  "image": "my_target.png",
  "detections": [
    {"x": 412.7, "y": 198.3, "score": 0.94},
    ...
  ]
}
```

with coordinates in the **original** image pixel frame.

## Optional sub-pixel refinement

The single-pass head delivers ~1 px accuracy. For sub-pixel, pass `--refine`
to `predict`: each detection is re-encoded on a 2× upsampled ROI through the
same frozen backbone and head, and the closest peak inside the ROI replaces
the original prediction.

## Programmatic API

```python
from dinov3.eval.marker_detection import detect_markers
from dinov3.eval.marker_detection.inference import load_model_from_checkpoint

model, cfg = load_model_from_checkpoint("checkpoint_last.pt")
dets = detect_markers(model, "my_target.png")  # (N, 3) tensor of (x, y, score)
```

## File layout

```
dinov3/eval/marker_detection/
├── __init__.py
├── config.py             # MarkerDetectionConfig dataclass
├── decode.py             # NMS + top-K decoding to (x, y, score)
├── inference.py          # detect_markers(), tiled forward, overlay
├── loss.py               # focal heatmap loss + masked L1 offset loss
├── models/
│   ├── head.py           # MarkerCenterHead
│   └── wrapper.py        # BackboneWithMarkerHead (frozen backbone + head)
├── data/
│   ├── synth.py          # primitive marker renderers (plus/cross/quadrant/...)
│   └── dataset.py        # SyntheticMarkerDataset + target builders
├── refine.py             # optional stage-2 ROI refinement
├── run.py                # CLI: train / predict / predict-dir
└── tests/                # unit tests for synth, loss, decode, head
```

## Tests

```bash
pytest dinov3/eval/marker_detection/tests
```

The tests do not require pretrained DINOv3 weights or a GPU.
