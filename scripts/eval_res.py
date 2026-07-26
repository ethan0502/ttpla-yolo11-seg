#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluate a checkpoint on a TTPLA split at one or more inference sizes.

    python eval_res.py --weights runs/detect/yolo11s_seg/weights/best.pt \
        --split test --imgsz 1280
    python eval_res.py --weights ... --imgsz 640 960 1280   # size sweep
"""

from __future__ import annotations

import argparse

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="datasets/ttpla_yolo_seg/data.yaml")
    ap.add_argument("--split", default="test",
                    choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, nargs="+", default=[1280])
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    for sz in args.imgsz:
        m = YOLO(args.weights)  # fresh load per size: no warmup carry-over
        r = m.val(data=args.data, split=args.split, imgsz=sz,
                  device=args.device, verbose=False)
        print(f"IMGSZ {sz} split={args.split} "
              f"mAP50={r.box.map50:.4f} mAP50-95={r.box.map:.4f} "
              f"Line={r.box.maps[0]:.4f} Tower={r.box.maps[1]:.4f}")


if __name__ == "__main__":
    main()
