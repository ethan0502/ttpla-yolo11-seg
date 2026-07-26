#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sparse-validation trainer classes for faster TTPLA training (round3).

Per-epoch validation (181 val images @1280) costs a measurable share of every
training epoch. These trainers skip validation on most epochs and keep it:

* every TTPLA_VAL_INTERVAL-th epoch;
* for the last TTPLA_VAL_DENSE_TAIL epochs (best.pt fidelity -- round2's
  champion peaked at epoch 300/300); the final epoch always validates.

The skip decision is deliberately a pure function of (epoch, epochs, env):
in Ultralytics 8.3 DDP, validate() is a COLLECTIVE call that every rank
enters, so any rank-dependent input makes ranks disagree and deadlocks NCCL.
self.metrics is pre-seeded with zeros on rank 0 only (None on other ranks) --
gating on it hung p5_ddp2/p5r_ddp2 at the first skipped epoch, with rank 1
validating alone inside a collective. Stopper state is rank-0-only too; do
not consult it here.

Consequences of skipping:

* results.csv rows before the first due validation read 0 in the metric
  columns (Ultralytics pre-seeds them), later skipped rows repeat the last
  measured values; loss columns are always fresh;
* best.pt only updates at due epochs;
* EarlyStopping only advances at due epochs, so the effective patience
  granularity is the interval (irrelevant at patience=100, interval=5).

Configured via environment variables because Ultralytics re-launches DDP
training in a subprocess from a generated script: custom constructor args and
in-process callbacks are dropped there, but the environment (and this module,
via PYTHONPATH set by train.py) survives.

    TTPLA_VAL_INTERVAL    validate every N epochs (default 1 = every epoch)
    TTPLA_VAL_DENSE_TAIL  always validate the last N epochs (default 30)
"""

import os

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.models.yolo.segment import SegmentationTrainer


class _SparseVal:
    """Mixin: skip BaseTrainer.validate() on epochs where it is not due."""

    def validate(self):
        if self._validation_due():
            return super().validate()
        return self.metrics, self.fitness

    def _validation_due(self) -> bool:
        # Pure function of (epoch, epochs, env) -- every DDP rank must reach
        # the same answer, see module docstring.
        interval = int(os.getenv("TTPLA_VAL_INTERVAL", "1"))
        if interval <= 1:
            return True
        tail = max(1, int(os.getenv("TTPLA_VAL_DENSE_TAIL", "30")))
        epoch_no = self.epoch + 1  # trainer.epoch is 0-based
        return epoch_no % interval == 0 or epoch_no > self.epochs - tail


class SparseValDetectionTrainer(_SparseVal, DetectionTrainer):
    pass


class SparseValSegmentationTrainer(_SparseVal, SegmentationTrainer):
    pass
