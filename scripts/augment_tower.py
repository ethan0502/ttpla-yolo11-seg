#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline augmentation for the minority Tower class.

For every *training* image whose label file contains a Tower (class 1)
instance, writes two deterministic copies:
    <stem>_flip.jpg    horizontal flip, labels with cx' = 1 - cx
    <stem>_bright.jpg  brightness scaled by a seeded factor, labels unchanged

Idempotent: images whose stem already ends in _flip/_bright are never
re-augmented; --clean removes previously generated copies first.

Usage:
    python augment_tower.py --data datasets/ttpla_yolo --seed 42
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2

AUG_SUFFIXES = ("_flip", "_bright")
TOWER_CLASS = 1


def flip_label_line(line: str) -> str:
    """Mirror one YOLO label line horizontally.

    Handles both bbox lines (cls cx cy w h) and segmentation polygon lines
    (cls x1 y1 x2 y2 ...): every x coordinate becomes 1 - x.
    """
    tok = line.split()
    if len(tok) == 5:
        cls, cx, cy, w, h = tok
        return f"{cls} {1.0 - float(cx):.6f} {cy} {w} {h}"
    out = [tok[0]]
    for i, v in enumerate(tok[1:]):
        out.append(f"{1.0 - float(v):.6f}" if i % 2 == 0 else v)
    return " ".join(out)


def has_tower(label_path: Path) -> bool:
    return any(
        line.split()[0] == str(TOWER_CLASS)
        for line in label_path.read_text().splitlines()
        if line.strip()
    )


def find_train_image(img_dir: Path, stem: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png"):
        cand = img_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True,
                    help="YOLO dataset root (from prepare_ttpla.py)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--brightness-delta", type=float, default=0.35,
                    help="factor drawn from [1-d, 1+d]")
    ap.add_argument("--clean", action="store_true",
                    help="remove previously generated _flip/_bright files first")
    args = ap.parse_args()

    img_dir = args.data / "images" / "train"
    lbl_dir = args.data / "labels" / "train"
    if not lbl_dir.is_dir():
        print(f"error: {lbl_dir} not found - run prepare_ttpla.py first",
              file=sys.stderr)
        return 1

    if args.clean:
        removed = 0
        for d in (img_dir, lbl_dir):
            for f in d.iterdir():
                if f.stem.endswith(AUG_SUFFIXES):
                    f.unlink()
                    removed += 1
        print(f"cleaned {removed} previously augmented files")

    rng = random.Random(args.seed)
    tower_stems = sorted(
        p.stem for p in lbl_dir.glob("*.txt")
        if not p.stem.endswith(AUG_SUFFIXES) and has_tower(p)
    )

    n_new = 0
    for stem in tower_stems:
        img_path = find_train_image(img_dir, stem)
        if img_path is None:
            print(f"  [warn] no image for {stem} - skipped", file=sys.stderr)
            continue
        # brightness factor is drawn per-image regardless of skips so the
        # sequence stays deterministic for a given seed + stem order
        factor = 1.0 + rng.uniform(-args.brightness_delta, args.brightness_delta)
        label_lines = [
            line for line in (lbl_dir / f"{stem}.txt").read_text().splitlines()
            if line.strip()
        ]

        flip_img = img_dir / f"{stem}_flip{img_path.suffix}"
        if not flip_img.exists():
            img = cv2.imread(str(img_path))
            cv2.imwrite(str(flip_img), cv2.flip(img, 1))
            (lbl_dir / f"{stem}_flip.txt").write_text(
                "\n".join(flip_label_line(l) for l in label_lines) + "\n")
            n_new += 1

        bright_img = img_dir / f"{stem}_bright{img_path.suffix}"
        if not bright_img.exists():
            img = cv2.imread(str(img_path))
            cv2.imwrite(str(bright_img),
                        cv2.convertScaleAbs(img, alpha=factor, beta=0))
            (lbl_dir / f"{stem}_bright.txt").write_text(
                "\n".join(label_lines) + "\n")
            n_new += 1

    print(f"Tower images: {len(tower_stems)}, new augmented files: {n_new}, "
          f"train images now: {len(list(img_dir.glob('*.*')))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
