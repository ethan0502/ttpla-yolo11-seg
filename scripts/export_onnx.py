#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Export trained weights to ONNX for edge deployment.

Exports best.pt at a small inference size (default 320), copies it plus a
classes.txt into the deploy dir, then self-checks the graph with
onnxruntime (input/output shapes). Handles both detection checkpoints
(single output) and segmentation checkpoints (detection head + mask
prototype tensor).

Usage:
    python export_onnx.py --weights runs/detect/yolo11s_seg/weights/best.pt \
        --imgsz 640 --out deploy
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--out", type=Path, default=Path("deploy"))
    ap.add_argument("--opset", type=int, default=12,
                    help="12 is a safe floor for older Jetson ORT builds")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    class_names = [model.names[i] for i in sorted(model.names)]
    is_seg = getattr(model, "task", None) == "segment"
    onnx_path = Path(model.export(format="onnx", imgsz=args.imgsz,
                                  opset=args.opset, dynamic=False,
                                  simplify=True))

    args.out.mkdir(parents=True, exist_ok=True)
    dst = args.out / "best.onnx"
    shutil.copy2(onnx_path, dst)
    (args.out / "classes.txt").write_text("\n".join(class_names) + "\n")
    print(f"wrote {dst} and classes.txt ({class_names})")

    # self-check with onnxruntime
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    dummy = np.zeros((1, 3, args.imgsz, args.imgsz), dtype=np.float32)
    outs = sess.run(None, {inp.name: dummy})
    n_anchors = sum((args.imgsz // s) ** 2 for s in (8, 16, 32))

    if is_seg:
        # Segmentation export: detection head (1, 4+nc+nm, n_anchors) plus a
        # mask-prototype tensor (1, nm, proto_h, proto_w), nm=32 by default.
        nm = 32
        det_expected = (1, 4 + len(class_names) + nm, n_anchors)
        det_out = next((o for o in outs if o.ndim == 3), None)
        proto_out = next((o for o in outs if o.ndim == 4), None)
        print(f"self-check (seg): input {inp.shape}, "
              f"{len(outs)} outputs {[tuple(o.shape) for o in outs]} "
              f"(expected det {det_expected}, proto (1, {nm}, H, W))")
        if det_out is None or proto_out is None:
            print("error: expected one 3D detection output and one 4D "
                  "mask-prototype output", file=sys.stderr)
            return 1
        if tuple(det_out.shape) != det_expected:
            print("error: unexpected detection-head output shape",
                  file=sys.stderr)
            return 1
        if proto_out.shape[1] != nm:
            print("error: unexpected mask-prototype channel count",
                  file=sys.stderr)
            return 1
    else:
        out = outs[0]
        expected = (1, 4 + len(class_names), n_anchors)
        print(f"self-check: input {inp.shape}, output {out.shape} "
              f"(expected {expected})")
        if tuple(out.shape) != expected:
            print("error: unexpected ONNX output shape", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
