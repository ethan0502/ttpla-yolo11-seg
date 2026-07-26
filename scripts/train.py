#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Train YOLOv8 on the TTPLA Line/Tower dataset.

Two hyperparameter profiles (thesis Table 4-2, corrected to legal values):
    baseline   Ultralytics defaults: mosaic=1.0 mixup=0.15 scale=0.5 box=7.5
    optimized  mosaic=0.5 close_mosaic=30 mixup=0.0 scale=0.2 box=8.5

close_mosaic=N disables Mosaic for the LAST N epochs (Ultralytics semantics).

Thesis full run:   python train.py --model yolov8s.pt --profile optimized \
                       --data datasets/ttpla_yolo/data.yaml
Local smoke run:   python train.py --model yolov8n.pt --profile optimized \
                       --data datasets/smoke_yolo/data.yaml \
                       --imgsz 320 --epochs 1 --batch 2 --device cpu --workers 0

Speed (round3): --fast bundles deterministic=False + torch.compile + sparse
validation (every 5 epochs, last 30 always dense) + plots=False; each piece
can be overridden individually (--deterministic, --no-compile,
--val-interval, --plots). Multi-GPU DDP: --device 0,1 -- Ultralytics splits
the global --batch across GPUs, so --batch 16 on 2 GPUs keeps round2's
per-GPU batch 8 BN/accumulate semantics (see TRAINING_SPEED.md).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

PROFILES = {
    "baseline": dict(mosaic=1.0, mixup=0.15, scale=0.5, box=7.5,
                     optimizer="auto"),
    "optimized": dict(mosaic=0.5, close_mosaic=30, mixup=0.0, scale=0.2,
                      box=8.5, optimizer="auto"),
    # 2026-07-14 ablation: default augs proved stronger than "optimized" on
    # YOLO11s; push one notch further (more mixup + cosine LR)
    "baseline_plus": dict(mosaic=1.0, mixup=0.2, scale=0.5, box=7.5,
                          optimizer="auto", cos_lr=True),
}


def pick_device(arg: str):
    if arg != "auto":
        return arg
    import torch

    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_override(text: str):
    """CLI K=V string -> (key, typed value) for Ultralytics train() kwargs."""
    key, sep, val = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"--override needs K=V, got {text!r}")
    low = val.lower()
    if low in {"true", "false"}:
        return key, low == "true"
    if low in {"none", "null"}:
        return key, None
    for cast in (int, float):
        try:
            return key, cast(val)
        except ValueError:
            pass
    return key, val


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="yolov8s.pt",
                    help="yolov8n.pt / yolov8s.pt / path to last.pt, or a "
                         "model yaml like yolov8s-p2.yaml (see --weights)")
    ap.add_argument("--weights", default=None,
                    help="with a yaml --model: pretrained .pt to transfer "
                         "matching layers from (e.g. yolov8s.pt)")
    ap.add_argument("--profile", choices=PROFILES, default="optimized")
    ap.add_argument("--data", type=Path, required=True, help="data.yaml path")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8,
                    help="global batch; with DDP it is split across GPUs")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--device", default="auto",
                    help="cuda id(s): 0, or 0,1 for DDP; cpu/mps/auto")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", action="store_true",
                    help="cache decoded images in RAM (needs ~5 GB for TTPLA "
                         "at 1280; big speed-up when disk decode is the "
                         "bottleneck)")
    ap.add_argument("--project", default="runs/detect")
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="resume an interrupted run (pass its last.pt as --model)")
    ap.add_argument("--eval-test", action="store_true",
                    help="after training, evaluate best.pt on the test split")
    ap.add_argument("--seed", type=int, default=42, help="global RNG seed")
    ap.add_argument("--fast", action="store_true",
                    help="speed bundle: deterministic=False + torch.compile "
                         "+ sparse validation (--val-interval 5) + plots=False")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="torch.compile the model (default: only with --fast)")
    ap.add_argument("--deterministic", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="deterministic cudnn kernels (default: off with "
                         "--fast, on otherwise)")
    ap.add_argument("--plots", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="save training plots (default: off with --fast)")
    ap.add_argument("--val-interval", type=int, default=None, metavar="N",
                    help="validate every N epochs, last --val-dense-tail "
                         "epochs always (default: 1, or 5 with --fast)")
    ap.add_argument("--val-dense-tail", type=int, default=30, metavar="N",
                    help="with --val-interval: validate every epoch for the "
                         "last N epochs (default 30)")
    ap.add_argument("--override", action="append", default=[], metavar="K=V",
                    type=parse_override,
                    help="extra Ultralytics train() kwarg, repeatable; wins "
                         "over profile and flags (e.g. --override mixup=0.2)")
    args = ap.parse_args()

    from ultralytics import YOLO

    device = pick_device(args.device)
    name = args.name or f"{Path(args.model).stem}_{args.profile}"
    deterministic = (args.deterministic if args.deterministic is not None
                     else not args.fast)
    do_compile = args.compile if args.compile is not None else args.fast
    plots = args.plots if args.plots is not None else not args.fast
    val_interval = (args.val_interval if args.val_interval is not None
                    else (5 if args.fast else 1))
    print(f"model={args.model} profile={args.profile} device={device} "
          f"imgsz={args.imgsz} batch={args.batch} epochs={args.epochs} "
          f"seed={args.seed} deterministic={deterministic} "
          f"compile={do_compile} plots={plots} val_interval={val_interval}")

    model = YOLO(args.model)
    if args.weights:
        model = model.load(args.weights)  # transfer matching layers

    trainer_cls = None
    if val_interval > 1:
        os.environ["TTPLA_VAL_INTERVAL"] = str(val_interval)
        os.environ["TTPLA_VAL_DENSE_TAIL"] = str(args.val_dense_tail)
        # DDP re-launches training in a subprocess that must be able to
        # import ttpla_fast from this directory
        proj_dir = str(Path(__file__).resolve().parent)
        pypath = os.environ.get("PYTHONPATH", "")
        if proj_dir not in pypath.split(os.pathsep):
            os.environ["PYTHONPATH"] = (proj_dir + (os.pathsep + pypath
                                                    if pypath else ""))
        from ttpla_fast import (SparseValDetectionTrainer,
                                SparseValSegmentationTrainer)
        trainer_cls = (SparseValSegmentationTrainer
                       if model.task == "segment"
                       else SparseValDetectionTrainer)

    train_kwargs = dict(
        data=str(args.data.resolve()),
        imgsz=args.imgsz,
        batch=args.batch,
        epochs=args.epochs,
        device=device,
        workers=args.workers,
        cache="ram" if args.cache else False,
        seed=args.seed,
        deterministic=deterministic,
        compile=do_compile,
        plots=plots,
        # absolute path: Ultralytics nests multi-part relative projects
        # under its global runs_dir (runs/detect/runs/detect/<name>)
        project=str(Path(args.project).resolve()),
        name=name,
        resume=args.resume,
    )
    train_kwargs.update(PROFILES[args.profile])
    train_kwargs.update(dict(args.override))
    model.train(trainer=trainer_cls, **train_kwargs)

    if args.eval_test:
        best = Path(model.trainer.save_dir) / "weights" / "best.pt"
        print(f"evaluating {best} on test split")
        metrics = YOLO(str(best)).val(data=str(args.data.resolve()),
                                      split="test", imgsz=args.imgsz,
                                      device=device)
        print(f"test mAP50={metrics.box.map50:.4f} "
              f"mAP50-95={metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
