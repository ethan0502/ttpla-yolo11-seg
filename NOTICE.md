# Notice

## License

This repository is licensed under the **GNU Affero General Public License v3.0
(AGPL-3.0-or-later)** — see [`LICENSE`](LICENSE).

The training/export code here is built directly on top of
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (YOLO11 /
YOLOv8), whose code and published pretrained checkpoints are themselves
licensed AGPL-3.0 (Ultralytics offers a separate Enterprise license for
closed-source use — see their
[licensing page](https://ultralytics.com/license)). Since the released
`yolo11s_seg` weights are a fine-tune of Ultralytics' pretrained
`yolo11s-seg.pt` checkpoint, they and this repository's own code are
distributed under the same AGPL-3.0 terms to stay consistent with upstream,
rather than defaulting to a permissive license that wouldn't actually apply
to the model weights.

## Dataset attribution

Training and evaluation use the **TTPLA** dataset (Apache License 2.0,
Copyright 2020 Rabab Abdelfattah):

> Abdelfattah R, Wang X, Wang S. *TTPLA: An Aerial-Image Dataset for
> Detection and Segmentation of Transmission Towers and Power Lines.*
> ACCV 2020.

Raw TTPLA imagery is **not** redistributed in this repository — see
[`README.md`](README.md) for how to obtain it from the official source.
The official train/val/test split lists under
[`third_party/ttpla_splits/`](third_party/ttpla_splits/) are copied
verbatim from the TTPLA dataset repository
(<https://github.com/R3ab/ttpla_dataset>) under Apache-2.0; see
[`third_party/ttpla_splits/NOTICE.md`](third_party/ttpla_splits/NOTICE.md).

## Benchmark baseline

The literature baseline quoted in [`benchmarks/README.md`](benchmarks/README.md)
(YOLACT ResNet-101@700, mAP50 43.19% / mAP50-95 22.96%) is the number
reported in the TTPLA paper above, on the same official 220-image held-out
test set used here. It is quoted for comparison only; no code or weights
from that baseline are included in this repository.
