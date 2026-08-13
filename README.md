# TTPLA YOLO11-seg — power line & utility tower detection for drone obstacle avoidance

**Timeline.** The pipeline here grew out of a YOLOv8 detector built
during a drone-vision internship in July 2026; the YOLO11-seg model and
every result reported below were trained and evaluated afterwards on my
own hardware. Published 26 July 2026, so the commit history starts at
release — the underlying evidence (training curves, `args.yaml`,
per-class results, and ablations) is in [`benchmarks/`](benchmarks/).

A YOLO11s segmentation model for detecting power lines (`Line`) and
transmission towers (`Tower`) from a low-altitude drone's forward camera,
plus the full training pipeline and a Jetson-ready ONNX deployment script
with SAFE / WARNING / DANGER risk assessment.

Trained and evaluated on [TTPLA](https://github.com/R3ab/ttpla_dataset)
(Abdelfattah et al., ACCV 2020). On TTPLA's official 220-image held-out test
set, this model beats the dataset paper's own baseline by **+33.4pp mAP50 /
+39.9pp mAP50-95** — see [`benchmarks/`](benchmarks/) for the full,
protocol-matched comparison.

| Model | mAP50 | mAP50-95 |
|---|---|---|
| TTPLA paper baseline (YOLACT ResNet-101@700) | 43.19% | 22.96% |
| **yolo11s_seg (this repo)** | **76.59%** | **62.84%** |

Weights: [Hugging Face — `ethan0502/ttpla-yolo11-seg`](https://huggingface.co/ethan0502/ttpla-yolo11-seg).

## Why segmentation, not just detection

TTPLA's annotations are polygons. Converting them to axis-aligned boxes (the
usual detection path) throws away the true shape of a thin power line — a
box around a cable is mostly background. Training with segmentation
supervision keeps that shape information; at inference you can still take
just the boxes (cheap, drop-in) or use the predicted masks for true-pixel
risk assessment. Full writeup, ablations, and per-class numbers in
[`benchmarks/README.md`](benchmarks/README.md).

![bbox vs mask annotation](benchmarks/assets/annotation_bbox_vs_mask.svg)

## Architecture & pipeline

### End-to-end: data → train → export → deploy

![data to train to export to deploy pipeline](assets/pipeline.svg)

### Deployment: two ways to consume the same segmentation ONNX

![deployment consumption paths](assets/deployment_paths.svg)

For a thin power line, the bounding-box area can overstate true pixel
coverage by 3-4x (compare `demo/out_boxonly.mp4` vs `demo/out_fullmask.mp4`)
— the mask path is the more faithful "will the flight path actually hit the
line" signal, at the cost of decoding the extra mask branch.

### Risk logic: danger zone + area ratio

![risk zone and decision logic](deploy/assets/risk_zone.svg)

### Why the segmentation head is nearly free

Detection and segmentation share the same backbone, neck, and box/class
head — segmentation only adds a small mask-coefficient branch and a
prototype module, so a seg checkpoint can be deployed box-only at
effectively the same cost as a plain detector, or with masks enabled when
you need true-pixel risk assessment.

![YOLO11s-seg architecture](assets/architecture.svg)

## Demo

Same flight clip, same frame, two deployment scripts — this is the
box-vs-mask risk gap in practice, not just theory:

| `drone_obstacle_avoidance_seg_boxonly.py` (box-only) | `drone_obstacle_avoidance_seg.py` (box + mask) |
|---|---|
| ![box-only overlay, frame 10: DANGER](demo/frames/boxonly_sample.jpg) | ![box+mask overlay, frame 10: WARNING](demo/frames/fullmask_sample.jpg) |
| bounding boxes cover open air around the lines → **DANGER** | true mask pixel coverage is much smaller → **WARNING** |

Full clips: [`demo/out_boxonly.mp4`](demo/out_boxonly.mp4) /
[`demo/out_fullmask.mp4`](demo/out_fullmask.mp4).

## Repo layout

```
scripts/    data prep, training, evaluation, ONNX export
deploy/     Jetson-ready ONNX Runtime inference with risk assessment
third_party/ TTPLA official split files (Apache-2.0, see NOTICE.md)
benchmarks/ benchmark tables, ablations, and evidence (curves, args.yaml)
demo/       annotated example videos
tests/      unit tests for the risk logic, data prep, and augmentation
```

## Quickstart

### 1. Get the data

Download TTPLA from the [official repository](https://github.com/R3ab/ttpla_dataset)
(raw images + LabelMe JSON annotations are not redistributed here — see
`NOTICE.md`). Then build the YOLO segmentation dataset using this project's
official-split lists:

```bash
python scripts/prepare_ttpla.py --raw /path/to/ttpla_raw --out datasets/ttpla_yolo_seg \
    --splits third_party/ttpla_splits --seed 42 --symlink --seg
python scripts/augment_tower.py --data datasets/ttpla_yolo_seg --seed 42
```

### 2. Train

```bash
# champion: YOLO11s-seg, default hyperparameters, 1280px, 300 epochs
python scripts/train.py --model yolo11s-seg.pt --profile baseline --imgsz 1280 \
    --batch 8 --epochs 300 --cache --workers 16 \
    --data datasets/ttpla_yolo_seg/data.yaml --eval-test

# optional: 640px deployment fine-tune, starting from the checkpoint above
python scripts/train.py --model runs/detect/yolo11s_seg/weights/best.pt \
    --profile baseline --imgsz 640 --batch 32 --epochs 150 --cache --workers 16 \
    --data datasets/ttpla_yolo_seg/data.yaml --eval-test
```

### 3. Export to ONNX

```bash
python scripts/export_onnx.py --weights runs/detect/yolo11s_seg_ft640/weights/best.pt \
    --imgsz 640 --out deploy_seg640
```

### 4. Run the deployment risk-assessment pipeline

Two consumption modes for the same segmentation ONNX export — box+mask uses
true mask pixel area/centroid for risk assessment (recommended: a bounding
box around a thin line overstates true coverage by 3-4x), box-only is a
minimal-change, detection-only-equivalent path:

```bash
# box + mask (recommended)
python deploy/drone_obstacle_avoidance_seg.py \
    --model deploy_seg640/best.onnx --classes deploy_seg640/classes.txt \
    --source flight.mp4 --imgsz 640 --ra-danger 0.02 --ra-warning 0.006 \
    --no-display --save out.mp4

# box-only (minimal change from a plain detector)
python deploy/drone_obstacle_avoidance_seg_boxonly.py \
    --model deploy_seg640/best.onnx --classes deploy_seg640/classes.txt \
    --source flight.mp4 --imgsz 640 --no-display --save out.mp4
```

Weights (`best.pt` for both the 1280px and 640px checkpoints, plus the
exported `best.onnx`) are hosted on Hugging Face rather than committed to
this repo — see the model card link above.

### 5. Tests

```bash
pip install -r requirements.txt
pytest tests/
```

## License

AGPL-3.0-or-later — see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md)
for why (this builds on Ultralytics YOLO, itself AGPL-3.0) and for dataset
attribution.

## Citation

If you use this dataset, please cite the original TTPLA paper:

```
Abdelfattah R, Wang X, Wang S. TTPLA: An Aerial-Image Dataset for Detection
and Segmentation of Transmission Towers and Power Lines. ACCV 2020.
```
