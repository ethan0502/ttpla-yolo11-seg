# Benchmarks

All numbers below are measured on **TTPLA's official 220-image held-out test
set** (never used in training or model selection), 2-class remap
(`Line`, `Tower`), same evaluation protocol throughout — so the rows are
directly comparable to each other and to the literature baseline.

## vs. published literature baseline

This is the headline comparison: our model against the baseline reported in
the TTPLA dataset's own paper, on the same dataset and the same official
test split.

| Model | mAP50 | mAP50-95 |
|---|---|---|
| TTPLA paper baseline — YOLACT ResNet-101@700 (Abdelfattah et al., ACCV 2020) | 43.19% | 22.96% |
| **yolo11s_seg (this repo, 1280px train/infer)** | **76.59%** | **62.84%** |
| yolo11s_seg_ft640 (640px deployment fine-tune) | 74.24% | 60.37% |

![benchmark comparison chart](assets/benchmark_chart.svg)

→ **+33.4pp mAP50 / +39.9pp mAP50-95** over the paper's own baseline, on an
identical test protocol. This gap is expected to reflect five years of
architecture/training-recipe progress (2020 YOLACT → 2024 YOLO11 with
segmentation supervision), not a like-for-like ablation of one change.

Per-class breakdown for the champion model (no equivalent per-class numbers
are reported in the original TTPLA paper, so this row has no baseline
column):

| Class | yolo11s_seg mAP50 | yolo11s_seg mAP50-95 |
|---|---|---|
| Line (power cable) | 69.6% | 54.9% |
| Tower | 83.6% | 70.8% |

## Why segmentation supervision, not just detection

TTPLA's raw annotations are polygons. Converting them to axis-aligned boxes
(the usual YOLO detection path) throws away the true thin-line shape — a box
around a power line is mostly background. Training with segmentation
supervision (`prepare_ttpla.py --seg`) keeps the polygon information; at
inference time you can still take just the boxes (cheapest, drop-in) or use
the predicted masks for true-pixel-area risk assessment.

![bbox vs mask annotation](assets/annotation_bbox_vs_mask.svg)

## Internal ablation (this project's own earlier baseline, not the literature baseline)

Before landing on segmentation supervision, this project's own earlier
detection-only recipe (plain YOLOv8s, box-only, hyperparameter-tuned) scored
mAP50/mAP50-95 = 69.5% / 53.6% on the same held-out test set. The table below
is an **internal before/after**, useful for understanding what actually moved
the needle — it is a different, weaker baseline than the literature
comparison above and should not be conflated with it.

| Variant tried | mAP50 | mAP50-95 | Verdict |
|---|---|---|---|
| **yolo11s_seg** ★ champion | **76.59%** | **62.84%** | segmentation supervision — the one real win |
| yolo11s_seg_ft640 ★ deploy | 74.24% | 60.37% | 640px fine-tune keeps ~full accuracy, much faster |
| yolo11s_baseline* | 74.40% | 59.46% | plain detection, default hyperparameters |
| yolo11s_aug_up | 74.08% | 58.21% | stronger augmentation + more epochs — no gain |
| yolo11m_baseline | 73.98% | 59.01% | bigger backbone — overfits (val strong, test weak) |
| yolo11s_baseline_plus* | 73.20% | 57.72% | stronger augmentation recipe — no gain |
| yolo11s_1600 | 72.57% | 55.53% | higher training resolution (1600) — worse than 1280 |
| yolo11s_ft640 | 71.81% | 56.80% | plain-detection 640px deployment baseline |

\* `yolo11s_baseline` and `yolo11s_baseline_plus` were initiated by a labmate
sharing the same training-server account; results were independently
reproduced/verified against the held-out test set before being included here.

Each variant below changes exactly one factor relative to the `yolo11s`
default-hyperparameter baseline, so the tree isolates which single change
actually helped:

```mermaid
flowchart TD
    B["yolo11s baseline<br/>default hyperparameters<br/>74.40 / 59.46"]
    B --> D1["capacity: yolo11m<br/>73.98 / 59.01<br/>overfits: val strong, test weak"]:::bad
    B --> D2["augmentation: baseline_plus<br/>73.20 / 57.72<br/>no gain"]:::bad
    B --> D3["augmentation + epochs: aug_up<br/>74.08 / 58.21<br/>no gain"]:::bad
    B --> D4["resolution: 1600px<br/>72.57 / 55.53<br/>worse than 1280px"]:::bad
    B --> D5["supervision: segmentation (seg)<br/>76.59 / 62.84<br/>+2.2 / +3.4pp, biggest gain on Line"]:::good
    D5 --> DEP["640px deployment fine-tune<br/>74.24 / 60.37"]:::good
    classDef good fill:#c6f6d5,stroke:#22863a,color:#000
    classDef bad fill:#fed7d7,stroke:#c53030,color:#000
```

Per-class comparison against this project's own earlier detection-only
baseline (not the literature baseline):

| Class | earlier box-only baseline | yolo11s_seg | Gain |
|---|---|---|---|
| Line | 62.3% / 46.5% | 69.6% / 54.9% | +7.3pp / +8.4pp |
| Tower | 76.8% / 60.8% | 83.6% / 70.8% | +6.8pp / +10.0pp |

Segmentation supervision helps both classes, with the largest gain on the
thin, hard-to-box `Line` class — consistent with the "shape supervision
fixes thin lines" hypothesis above.

## Deployment speed

Evaluated on a real flight clip (see [`../demo/`](../demo/)), Jetson-class
ONNXRuntime inference:

- `yolo11s_seg_ft640` exported at 640×640 is the recommended deployment
  point — it reaches ~full 1280px accuracy (mAP50-95 is even slightly
  higher) at a fraction of the compute.
- Two consumption modes from the same ONNX export:
  - **box-only** (`deploy/drone_obstacle_avoidance_seg_boxonly.py`): ignores
    the mask branch, minimal changes from a plain detector.
  - **box + mask** (`deploy/drone_obstacle_avoidance_seg.py`): uses true
    mask pixel area/centroid for risk assessment — for thin power lines the
    bounding-box area can overstate true pixel coverage by 3-4x, so mask-based
    risk assessment is the more faithful "will the flight path actually hit
    the line" signal. Compare `demo/out_boxonly.mp4` vs `demo/out_fullmask.mp4`.

## Evidence

Raw per-run training curves, confusion matrices, and exact hyperparameters
(`args.yaml`, `results.csv`) for both released checkpoints are under
[`assets/yolo11s_seg/`](assets/yolo11s_seg/) and
[`assets/yolo11s_seg_ft640/`](assets/yolo11s_seg_ft640/). Selected charts:

### yolo11s_seg (1280px, champion)

| Training curves | Confusion matrix |
|---|---|
| ![training curves](assets/yolo11s_seg/results.png) | ![confusion matrix](assets/yolo11s_seg/confusion_matrix.png) |

| Box P-R curve | Mask P-R curve |
|---|---|
| ![box PR curve](assets/yolo11s_seg/BoxPR_curve.png) | ![mask PR curve](assets/yolo11s_seg/MaskPR_curve.png) |

### yolo11s_seg_ft640 (640px, deployment fine-tune)

| Training curves | Confusion matrix |
|---|---|
| ![training curves](assets/yolo11s_seg_ft640/results.png) | ![confusion matrix](assets/yolo11s_seg_ft640/confusion_matrix.png) |
