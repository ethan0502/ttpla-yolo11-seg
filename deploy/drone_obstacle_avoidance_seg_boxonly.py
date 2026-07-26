#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Real-time UAV obstacle warning — seg model, BOX-ONLY (option ②).

Same SAFE/WARNING/DANGER logic as drone_obstacle_avoidance.py, but reads a
YOLO11-**seg** ONNX (yolo11s_seg_ft640, deploy_seg640/best.onnx). A seg model
exports two outputs — a detection tensor (4 box + nc class + 32 mask coeffs)
and a mask prototype tensor. This variant uses ONLY the boxes: it ignores the
proto output and slices off the 32 mask-coefficient channels, so it is a
drop-in accuracy upgrade over the detection ONNX with no mask math.

Why bother vs the plain detector: the seg-trained weights localise the thin
Line class better (test 0.742/0.604 @640 vs the detector's 0.718/0.568), and
you pay nothing extra at runtime here. If you later want true wire geometry
(mask area/position instead of the bounding box), switch to the full version
drone_obstacle_avoidance_seg.py.

    python drone_obstacle_avoidance_seg_boxonly.py \
        --model deploy_seg640/best.onnx --classes deploy_seg640/classes.txt \
        --source flight.mp4 --imgsz 640 --no-display --save out.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np

SAFE, WARNING, DANGER = "SAFE", "WARNING", "DANGER"
RISK_ORDER = {SAFE: 0, WARNING: 1, DANGER: 2}
RISK_COLOR = {SAFE: (0, 200, 0), WARNING: (0, 220, 255), DANGER: (0, 0, 255)}


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


# ---------------------------------------------------------------- inference

def create_session(model_path: str, providers_arg: str):
    import onnxruntime as ort

    wanted = {
        "auto": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "cpu": ["CPUExecutionProvider"],
    }[providers_arg]
    available = ort.get_available_providers()
    providers = [p for p in wanted if p in available] or ["CPUExecutionProvider"]
    sess = ort.InferenceSession(model_path, providers=providers)
    print(f"[init] onnxruntime providers: {sess.get_providers()}")
    return sess


def pick_detection_output(outputs: list[np.ndarray]) -> np.ndarray:
    """Return the detection tensor (ndim 3), ignoring the seg proto (ndim 4).

    Works for both a detection ONNX (single 3-D output) and a seg ONNX
    (detection 3-D + proto 4-D).
    """
    dets = [o for o in outputs if o.ndim == 3]
    if not dets:
        raise SystemExit("no detection-shaped output found in model")
    return dets[0]


def letterbox(img: np.ndarray, new: int, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new / h, new / w)
    nw, nh = round(w * r), round(h * r)
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (new - nw) / 2, (new - nh) / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def preprocess(frame: np.ndarray, imgsz: int):
    padded, ratio, (dw, dh) = letterbox(frame, imgsz)
    blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(blob, 0), ratio, (dw, dh)


def decode_predictions(det_out: np.ndarray, num_classes: int, ratio: float,
                       dwdh, conf_th: float, iou_th: float,
                       frame_shape) -> list[Detection]:
    """Seg/detection raw output (1, 4+nc+nm, N) -> NMS detections, boxes only.

    Class scores are strictly columns [4 : 4+nc]; any trailing columns (the 32
    mask coefficients of a seg model) are ignored.
    """
    p = det_out[0].T  # (N, 4+nc+nm)
    cls_scores = p[:, 4:4 + num_classes]
    scores = cls_scores.max(axis=1)
    keep = scores >= conf_th
    if not keep.any():
        return []
    p, scores = p[keep], scores[keep]
    classes = cls_scores[keep].argmax(axis=1)

    dw, dh = dwdh
    fh, fw = frame_shape[:2]
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    x1 = np.clip((cx - w / 2 - dw) / ratio, 0, fw)
    y1 = np.clip((cy - h / 2 - dh) / ratio, 0, fh)
    x2 = np.clip((cx + w / 2 - dw) / ratio, 0, fw)
    y2 = np.clip((cy + h / 2 - dh) / ratio, 0, fh)

    boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
    idx = cv2.dnn.NMSBoxes(boxes_xywh.tolist(), scores.tolist(), conf_th, iou_th)
    idx = np.array(idx).reshape(-1)
    return [Detection(float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]),
                      float(scores[i]), int(classes[i])) for i in idx]


# ---------------------------------------------------------------- risk logic

def danger_zone(frame_w: float, frame_h: float, zone_frac: float):
    zx1 = frame_w * (1 - zone_frac) / 2
    zy1 = frame_h * (1 - zone_frac) / 2
    return zx1, zy1, frame_w - zx1, frame_h - zy1


def assess_detection(det: Detection, frame_w: float, frame_h: float,
                     zone_frac: float, ra_danger: float,
                     ra_warning: float) -> tuple[str, float, bool]:
    ra = det.area / (frame_w * frame_h)
    zx1, zy1, zx2, zy2 = danger_zone(frame_w, frame_h, zone_frac)
    cx, cy = det.center
    in_zone = zx1 <= cx <= zx2 and zy1 <= cy <= zy2
    if ra >= ra_danger and in_zone:
        return DANGER, ra, in_zone
    if ra >= ra_warning or in_zone:
        return WARNING, ra, in_zone
    return SAFE, ra, in_zone


def assess_frame(dets, frame_w, frame_h, zone_frac, ra_danger, ra_warning):
    worst = SAFE
    for det in dets:
        level, _, _ = assess_detection(det, frame_w, frame_h, zone_frac,
                                       ra_danger, ra_warning)
        if RISK_ORDER[level] > RISK_ORDER[worst]:
            worst = level
    return worst


# ---------------------------------------------------------------- rendering

def draw_overlay(frame, dets, class_names, state, fps, frame_idx, zone_frac,
                 ra_danger, ra_warning):
    fh, fw = frame.shape[:2]
    zx1, zy1, zx2, zy2 = (int(v) for v in danger_zone(fw, fh, zone_frac))
    cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (0, 220, 255), 1)

    for det in dets:
        level, ra, _ = assess_detection(det, fw, fh, zone_frac,
                                        ra_danger, ra_warning)
        color = RISK_COLOR[level]
        p1, p2 = (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2))
        cv2.rectangle(frame, p1, p2, color, 2)
        name = class_names[det.cls] if det.cls < len(class_names) else str(det.cls)
        label = f"{name} {det.conf:.2f} {ra * 100:.1f}%"
        cv2.putText(frame, label, (p1[0], max(15, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    banner = f"{state} | FPS {fps:.1f} | frame {frame_idx}"
    cv2.rectangle(frame, (0, 0), (fw, 34), (30, 30, 30), -1)
    cv2.putText(frame, banner, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                RISK_COLOR[state], 2)
    return frame


# ---------------------------------------------------------------- main loop

def open_source(source: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"error: cannot open source {source!r}")
    return cap


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model", required=True, help="path to seg best.onnx")
    ap.add_argument("--classes", required=True, help="path to classes.txt")
    ap.add_argument("--source", default="0",
                    help="camera index, video file, or rtsp:// URL")
    ap.add_argument("--imgsz", type=int, default=640,
                    help="must match export (deploy_seg640 = 640)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--danger-zone", type=float, default=1 / 3)
    ap.add_argument("--ra-danger", type=float, default=0.12)
    ap.add_argument("--ra-warning", type=float, default=0.04)
    ap.add_argument("--providers", choices=["auto", "cuda", "cpu"],
                    default="auto")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--save", metavar="OUT.mp4", default=None)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    class_names = [l.strip() for l in open(args.classes, encoding="utf-8")
                   if l.strip()]
    nc = len(class_names)
    sess = create_session(args.model, args.providers)
    input_name = sess.get_inputs()[0].name

    cap = open_source(args.source)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps != src_fps or src_fps <= 0:
        src_fps = 30.0

    writer = None
    frame_idx = 0
    fps_smooth = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[info] end of stream")
                break
            t0 = time.perf_counter()

            blob, ratio, dwdh = preprocess(frame, args.imgsz)
            outputs = sess.run(None, {input_name: blob})
            det_out = pick_detection_output(outputs)
            dets = decode_predictions(det_out, nc, ratio, dwdh, args.conf,
                                      args.iou, frame.shape)
            state = assess_frame(dets, frame.shape[1], frame.shape[0],
                                 args.danger_zone, args.ra_danger,
                                 args.ra_warning)

            dt = time.perf_counter() - t0
            inst_fps = 1.0 / dt if dt > 0 else 0.0
            fps_smooth = inst_fps if frame_idx == 0 else (
                0.9 * fps_smooth + 0.1 * inst_fps)

            parts = []
            for det in dets:
                level, ra, in_zone = assess_detection(
                    det, frame.shape[1], frame.shape[0], args.danger_zone,
                    args.ra_danger, args.ra_warning)
                name = (class_names[det.cls] if det.cls < len(class_names)
                        else str(det.cls))
                parts.append(f"{name} {det.conf:.2f} ra={ra * 100:.1f}% "
                             f"in_zone={in_zone} [{level}]")
            print(f"[frame {frame_idx:06d}] {state:7s} "
                  f"fps={fps_smooth:5.1f}  " + ("; ".join(parts) or "-"))

            annotated = draw_overlay(frame, dets, class_names, state,
                                     fps_smooth, frame_idx, args.danger_zone,
                                     args.ra_danger, args.ra_warning)
            if args.save:
                if writer is None:
                    writer = cv2.VideoWriter(
                        args.save, cv2.VideoWriter_fourcc(*"mp4v"), src_fps,
                        (annotated.shape[1], annotated.shape[0]))
                writer.write(annotated)
            if not args.no_display:
                cv2.imshow("drone_obstacle_avoidance_seg_boxonly", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[info] quit requested")
                    break

            frame_idx += 1
            if args.max_frames and frame_idx >= args.max_frames:
                print(f"[info] reached --max-frames {args.max_frames}")
                break
    except KeyboardInterrupt:
        print("\n[info] interrupted")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            print(f"[info] saved {args.save}")
        if not args.no_display:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
