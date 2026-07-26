#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""TTPLA (LabelMe JSON) -> YOLO detection dataset.

Remaps the original 4 classes to 2 obstacle classes:
    cable                                  -> 0 Line
    tower_lattice / tower_tucohy / tower_wooden -> 1 Tower
    void / anything else                   -> skipped

Splits the official trainset 8:2 into train/val with a fixed seed and keeps
the official testset as the held-out test split, then writes an Ultralytics
data.yaml with an absolute `path:`.

Usage:
    python prepare_ttpla.py --raw datasets/ttpla_raw --out datasets/ttpla_yolo \
        --splits third_party/ttpla_splits --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

CLASS_NAMES = {0: "Line", 1: "Tower"}
IMG_EXTS = [".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"]


def map_label(raw: str) -> int | None:
    """Map a raw TTPLA label to a YOLO class id, or None to skip it."""
    label = raw.strip().lower()
    if label == "cable":
        return 0
    if label.startswith("tower"):
        return 1
    if label != "void":
        print(f"  [warn] unknown label {raw!r} - skipped", file=sys.stderr)
    return None


def densify_polygon(
    points: list[list[float]], step: float
) -> list[tuple[float, float]]:
    """Interpolate extra vertices along polygon edges every `step` px.

    TTPLA cable polygons have vertices hundreds of px apart; strip binning
    needs boundary samples inside every strip.
    """
    out: list[tuple[float, float]] = []
    n = len(points)
    for i in range(n):
        x1, y1 = points[i][0], points[i][1]
        x2, y2 = points[(i + 1) % n][0], points[(i + 1) % n][1]
        seg_len = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        k = max(1, int(seg_len / step))
        for j in range(k):
            t = j / k
            out.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
    return out


def split_cable_bboxes(
    points: list[list[float]], img_w: float, img_h: float, seg_px: float
) -> list[tuple[float, float, float, float]]:
    """Cable polygon -> tight per-strip bboxes along its dominant axis.

    A long/diagonal cable as one bbox is mostly background; slicing it into
    ~seg_px-long strips gives boxes that hug the wire. Returns normalized
    (cx, cy, w, h) tuples; may be empty for degenerate input.
    """
    if not points or img_w <= 0 or img_h <= 0:
        return []
    pts = [
        (min(max(x, 0.0), img_w), min(max(y, 0.0), img_h))
        for x, y in ((p[0], p[1]) for p in points)
    ]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    if max(w, h) <= 1.5 * seg_px:  # short cable: keep the single bbox
        bbox = polygon_to_yolo_bbox(points, img_w, img_h)
        return [bbox] if bbox else []
    dense = densify_polygon(points, step=seg_px / 16.0)
    dense = [
        (min(max(x, 0.0), img_w), min(max(y, 0.0), img_h)) for x, y in dense
    ]
    axis = 0 if w >= h else 1  # split along the longer image-axis extent
    lo = min(xs) if axis == 0 else min(ys)
    span = w if axis == 0 else h
    n_seg = max(1, round(span / seg_px))
    out = []
    for i in range(n_seg):
        a = lo + span * i / n_seg
        b = lo + span * (i + 1) / n_seg
        strip = [p for p in dense if a <= p[axis] <= b]
        if len(strip) < 2:
            continue
        sx = [p[0] for p in strip]
        sy = [p[1] for p in strip]
        x1, x2, y1, y2 = min(sx), max(sx), min(sy), max(sy)
        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            continue
        out.append(
            (
                (x1 + x2) / 2.0 / img_w,
                (y1 + y2) / 2.0 / img_h,
                (x2 - x1) / img_w,
                (y2 - y1) / img_h,
            )
        )
    return out


def polygon_to_yolo_bbox(
    points: list[list[float]], img_w: float, img_h: float
) -> tuple[float, float, float, float] | None:
    """Polygon points -> normalized (cx, cy, w, h), clamped to the image.

    Returns None for degenerate boxes (< 1 px wide or tall after clamping).
    """
    if not points or img_w <= 0 or img_h <= 0:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1 = min(max(min(xs), 0.0), img_w)
    x2 = min(max(max(xs), 0.0), img_w)
    y1 = min(max(min(ys), 0.0), img_h)
    y2 = min(max(max(ys), 0.0), img_h)
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        return None
    return (
        (x1 + x2) / 2.0 / img_w,
        (y1 + y2) / 2.0 / img_h,
        (x2 - x1) / img_w,
        (y2 - y1) / img_h,
    )


def find_image(raw_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        cand = raw_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    hits = list(raw_dir.rglob(f"{stem}.*"))
    for hit in hits:
        if hit.suffix in IMG_EXTS:
            return hit
    return None


def image_size(data: dict, img_path: Path) -> tuple[float, float]:
    w = float(data.get("imageWidth") or 0)
    h = float(data.get("imageHeight") or 0)
    if w > 0 and h > 0:
        return w, h
    import cv2  # lazy: only needed when JSON lacks dimensions

    img = cv2.imread(str(img_path))
    if img is None:
        return 0.0, 0.0
    return float(img.shape[1]), float(img.shape[0])


def polygon_to_yolo_seg(
    points: list[list[float]], img_w: float, img_h: float
) -> list[float] | None:
    """Polygon points -> normalized flat [x1 y1 x2 y2 ...], clamped.

    Returns None for degenerate polygons (<3 points or <1 px extent).
    """
    if len(points) < 3 or img_w <= 0 or img_h <= 0:
        return None
    xs = [min(max(p[0], 0.0), img_w) for p in points]
    ys = [min(max(p[1], 0.0), img_h) for p in points]
    if max(xs) - min(xs) < 1.0 or max(ys) - min(ys) < 1.0:
        return None
    out: list[float] = []
    for x, y in zip(xs, ys):
        out.extend((x / img_w, y / img_h))
    return out


def convert_one(
    json_path: Path, img_path: Path, out_label: Path, cable_split_px: float = 0,
    seg: bool = False,
) -> Counter:
    """Convert one LabelMe JSON to a YOLO label file. Returns class counts."""
    counts: Counter = Counter()
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    img_w, img_h = image_size(data, img_path)
    lines: list[str] = []
    for shape in data.get("shapes", []):
        cls = map_label(shape.get("label", ""))
        if cls is None:
            continue
        points = shape.get("points", [])
        if seg:
            poly = polygon_to_yolo_seg(points, img_w, img_h)
            if poly:
                lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in poly))
                counts[cls] += 1
            continue
        if cls == 0 and cable_split_px > 0:
            bboxes = split_cable_bboxes(points, img_w, img_h, cable_split_px)
        else:
            bbox = polygon_to_yolo_bbox(points, img_w, img_h)
            bboxes = [bbox] if bbox else []
        for bbox in bboxes:
            lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in bbox))
            counts[cls] += 1
    out_label.write_text("\n".join(lines) + ("\n" if lines else ""))
    return counts


def read_split(path: Path) -> list[str]:
    return [
        Path(line.strip()).stem
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def place(src: Path, dst: Path, use_symlink: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if use_symlink:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, required=True, help="dir with TTPLA jpg+json")
    ap.add_argument("--out", type=Path, required=True, help="output YOLO dataset dir")
    ap.add_argument("--splits", type=Path, required=True,
                    help="dir with official train.txt/test.txt (val.txt optional)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--include-official-val", action="store_true",
                    help="also shuffle the official val.txt images into the 8:2 pool")
    ap.add_argument("--symlink", action="store_true",
                    help="symlink images instead of copying (saves disk locally)")
    ap.add_argument("--seg", action="store_true",
                    help="write YOLO segmentation labels (normalized polygon "
                         "points) instead of bboxes; ignores --cable-split-px")
    ap.add_argument("--cable-split-px", type=float, default=0,
                    help="split cable polygons into tight bboxes every N px "
                         "along the dominant axis (0 = single bbox, original "
                         "behaviour); 640 works well for 3840x2160 TTPLA")
    args = ap.parse_args()

    pool = read_split(args.splits / "train.txt")
    if args.include_official_val and (args.splits / "val.txt").exists():
        pool += read_split(args.splits / "val.txt")
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    n_val = round(len(pool) * args.val_ratio)
    splits = {
        "train": pool[n_val:],
        "val": pool[:n_val],
        "test": read_split(args.splits / "test.txt"),
    }

    totals: dict[str, Counter] = {}
    for split, stems in splits.items():
        img_dir = args.out / "images" / split
        lbl_dir = args.out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        counts: Counter = Counter()
        n_ok = n_missing = n_background = 0
        for stem in stems:
            json_path = args.raw / f"{stem}.json"
            if not json_path.exists():
                hits = list(args.raw.rglob(f"{stem}.json"))
                json_path = hits[0] if hits else json_path
            img_path = find_image(args.raw, stem)
            if not json_path.exists() or img_path is None:
                print(f"  [warn] {split}: missing files for {stem} - skipped",
                      file=sys.stderr)
                n_missing += 1
                continue
            c = convert_one(json_path, img_path, lbl_dir / f"{stem}.txt",
                            cable_split_px=args.cable_split_px, seg=args.seg)
            place(img_path, img_dir / f"{stem}{img_path.suffix.lower()}",
                  args.symlink)
            if not c:
                n_background += 1
            counts += c
            n_ok += 1
        totals[split] = counts
        print(f"{split}: {n_ok} images "
              f"(Line={counts[0]}, Tower={counts[1]}, "
              f"background={n_background}, missing={n_missing})")

    yaml_path = args.out / "data.yaml"
    names = "\n".join(f"  {k}: {v}" for k, v in CLASS_NAMES.items())
    yaml_path.write_text(
        f"path: {args.out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"names:\n{names}\n"
    )
    print(f"wrote {yaml_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
