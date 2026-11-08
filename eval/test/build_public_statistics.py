#!/usr/bin/env python3
"""Build the two fixed public statistics files from the hidden activation generator.

The activation generator exists only in ``eval/test/``. Methods and the visible
train evaluator receive second-moment statistics instead of the generator, so
the calibration budget (32,768 vectors per layer) cannot be exceeded by drawing
more samples, and the population distribution behind the held-out probes is
not public. For the layer-wise squared output error that the benchmark scores,
E[x x^T] is the complete information the activations carry.

Outputs (committed to git):

* ``data/calibration/calibration_second_moments.safetensors``:
  ``<experiment>`` -> float32 512 x 512 E[x x^T] of the fixed calibration set,
  in the preprocessed (rotated) basis. Its diagonal is the calibration
  mean-square vector the evaluators' fixed baseline uses (stored bit for bit
  for the train evaluator; the hidden test recomputes it, which on a different
  CPU can differ in the last float bit).
* ``eval/train/train_probe_statistics.safetensors``:
  ``<experiment>.probe_second_moment`` -> float32 512 x 512 E[x x^T] of the
  visible train probes; ``<experiment>.calibration_mean_square`` -> float32 512
  diagonal of the calibration second moment (for the train-side baseline).

This is a maintenance step, not part of scoring: the hidden test regenerates
what it needs itself. The committed files are fixed data; rebuilding them on
another CPU can change float64 summation order and hence the last bits (the
reference rank moves by about 1e-6). Usage:
``python eval/test/build_public_statistics.py``.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from evaluate_layer_benchmark import (  # noqa: E402
    BENCHMARK_SEED,
    CALIBRATION_SAMPLES,
    COLS,
    EXPERIMENTS,
    REPO_ROOT,
    calibration_second_moment,
    draw_activations,
    rotate,
    rotation_signs,
    second_moment,
)

TRAIN_PROBE_SEED_OFFSET = 20_000
TRAIN_PROBE_SAMPLES = 32768
CALIBRATION_OUT = REPO_ROOT / "data" / "calibration" / "calibration_second_moments.safetensors"
TRAIN_OUT = REPO_ROOT / "eval" / "train" / "train_probe_statistics.safetensors"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    calibration: dict[str, torch.Tensor] = {}
    train: dict[str, torch.Tensor] = {}
    for index, (exp_name, _, _) in enumerate(EXPERIMENTS):
        signs = rotation_signs(index)
        cal_moment = calibration_second_moment(index, signs)
        calibration[exp_name] = cal_moment.float().contiguous()
        train[f"{exp_name}.calibration_mean_square"] = cal_moment.diagonal().float().contiguous()
        probes = rotate(draw_activations(TRAIN_PROBE_SAMPLES, index, BENCHMARK_SEED + TRAIN_PROBE_SEED_OFFSET + index), signs)
        train[f"{exp_name}.probe_second_moment"] = second_moment(probes).float().contiguous()
        del probes
        assert torch.equal(calibration[exp_name].diagonal(), train[f"{exp_name}.calibration_mean_square"])
        print(f"{exp_name}: calibration and train-probe second moments ({COLS} x {COLS})", flush=True)

    CALIBRATION_OUT.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        calibration,
        str(CALIBRATION_OUT),
        metadata={
            "content": "E[x x^T] of the fixed calibration activations, preprocessed basis, one 512x512 float32 matrix per experiment",
            "calibration_samples_per_experiment": str(CALIBRATION_SAMPLES),
        },
    )
    save_file(
        train,
        str(TRAIN_OUT),
        metadata={
            "content": "visible train-probe second moments and calibration mean squares, preprocessed basis",
            "probe_samples_per_experiment": str(TRAIN_PROBE_SAMPLES),
            "calibration_samples_per_experiment": str(CALIBRATION_SAMPLES),
        },
    )
    for path in (CALIBRATION_OUT, TRAIN_OUT):
        print(f"wrote {path.relative_to(REPO_ROOT)} sha256={sha256(path)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
