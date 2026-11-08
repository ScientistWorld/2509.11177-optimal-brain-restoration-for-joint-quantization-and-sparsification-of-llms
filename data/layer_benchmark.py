"""Public, method-independent inputs for the compressed-layer benchmark.

A method obtains everything it is allowed to use from here:

* the fixed source weight slices (first ``ROWS`` x ``COLS`` block of seven
  Qwen2.5-1.5B-Instruct layer-0 projection weights),
* the fixed orthogonal preprocessing (random-sign Hadamard transform) that is
  applied to both weights and activations before compression,
* the fixed calibration set of ``CALIBRATION_SAMPLES`` activation vectors per
  layer, provided as its second-moment matrix E[x x^T] (512 x 512, in the
  preprocessed basis). The layer-wise squared output error that the benchmark
  scores depends on the activations only through this matrix, so it carries
  all the calibration information the objective can use. Raw vectors and the
  generating distribution are not provided; held-out probes are independent
  draws from the same distribution that only the hidden evaluator produces.

The evaluators in ``eval/`` keep their own copies of the definitions they need
and never import this module, so editing this file cannot change how a
submission is scored.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "data" / "downloads" / "Qwen2.5-1.5B-Instruct"
CALIBRATION_FILE = REPO_ROOT / "data" / "calibration" / "calibration_second_moments.safetensors"

ROWS = 192
COLS = 512
# The calibration statistic averages 64 vectors per input dimension, the same
# ratio as the paper's 128 x 2048 calibration tokens for 4096-wide layers.
CALIBRATION_SAMPLES = 32768
ROTATION_SEED_BASE = 12_509

# Operating point enforced by the evaluator.
TARGET_MIN_SPARSITY = 0.5
TARGET_WEIGHT_BITS = 4

DEFAULT_TENSORS = [
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.self_attn.v_proj.weight",
    "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.up_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
]


def experiment_name(tensor_name: str) -> str:
    return "qwen25_15b_layer_reconstruction_" + tensor_name.split(".")[-2]


# ── Source weights ──────────────────────────────────────────────────────────


def read_bf16_slice(model_file: Path, tensor_name: str, rows: int = ROWS, cols: int = COLS) -> torch.Tensor:
    """Read the top-left ``rows`` x ``cols`` block of a BF16 safetensors tensor.

    Reads only the needed bytes instead of loading the 3 GB checkpoint.
    """
    with open(model_file, "rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_len))
        if tensor_name not in header:
            raise KeyError(f"{tensor_name} not found in {model_file}")
        info = header[tensor_name]
        if info["dtype"] != "BF16":
            raise ValueError(f"{tensor_name}: expected BF16, got {info['dtype']}")
        full_rows, full_cols = info["shape"]
        if rows > full_rows or cols > full_cols:
            raise ValueError(f"{tensor_name}: slice {rows}x{cols} exceeds {full_rows}x{full_cols}")
        base = 8 + header_len + info["data_offsets"][0]
        raw = bytearray()
        for row in range(rows):
            handle.seek(base + row * full_cols * 2)
            raw += handle.read(cols * 2)
    return torch.frombuffer(raw, dtype=torch.bfloat16).reshape(rows, cols).float()


def load_weight_slice(model_dir: Path, tensor_name: str, rows: int = ROWS, cols: int = COLS) -> torch.Tensor:
    model_file = Path(model_dir) / "model.safetensors"
    if not model_file.exists():
        raise FileNotFoundError(f"Expected single safetensors file at {model_file}; run scripts/download.sh")
    return read_bf16_slice(model_file, tensor_name, rows, cols)


# ── Fixed calibration statistic ─────────────────────────────────────────────


def calibration_second_moment(exp_index: int) -> torch.Tensor:
    """E[x x^T] over the fixed calibration set of one experiment (float32, 512 x 512).

    In the preprocessed basis: x is an activation vector after the fixed
    orthogonal transform, so ``W_pre @ x`` is the layer output for the
    preprocessed weight ``W_pre``. Its diagonal is the per-column mean square
    of the calibration activations. This is the whole calibration budget.
    """
    if not CALIBRATION_FILE.is_file():
        raise FileNotFoundError(f"calibration statistic missing: {CALIBRATION_FILE}")
    name = experiment_name(DEFAULT_TENSORS[exp_index])
    moment = load_file(str(CALIBRATION_FILE), device="cpu")[name]
    if tuple(moment.shape) != (COLS, COLS):
        raise ValueError(f"{name}: calibration statistic has shape {tuple(moment.shape)}")
    return moment.float().contiguous()


# ── Fixed orthogonal preprocessing ──────────────────────────────────────────


def _check_power_of_two(cols: int) -> None:
    if cols <= 0 or (cols & (cols - 1)) != 0:
        raise ValueError(f"Fixed orthogonal preprocessing requires a power-of-two column count, got {cols}")


def _orthogonal_transform_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Apply the benchmark's fixed normalized Walsh-Hadamard transform."""
    cols = x.shape[-1]
    _check_power_of_two(cols)
    y = x.float().contiguous().view(-1, cols)
    h = 1
    while h < cols:
        y = y.view(-1, cols // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.view(-1, cols)
        h *= 2
    return (y / (cols**0.5)).view_as(x)


def preprocessing_signs(cols: int, seed: int) -> torch.Tensor:
    """Deterministic random sign diagonal for the fixed preprocessing transform."""
    _check_power_of_two(cols)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.randint(0, 2, (cols,), generator=gen, dtype=torch.int8).float()
    return signs.mul_(2.0).sub_(1.0)


def experiment_signs(exp_index: int, cols: int = COLS) -> torch.Tensor:
    return preprocessing_signs(cols, ROTATION_SEED_BASE + exp_index)


def apply_fixed_preprocessing(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Right-multiply a matrix by the benchmark's fixed orthogonal transform."""
    if x.shape[-1] != signs.numel():
        raise ValueError(f"Rotation signs length {signs.numel()} != tensor width {x.shape[-1]}")
    return _orthogonal_transform_last_dim(x.float() * signs.to(dtype=torch.float32, device=x.device))


# ── Convenience bundle ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class BenchmarkLayer:
    index: int
    tensor_name: str
    experiment: str
    weight: torch.Tensor  # preprocessed (rotated) source weight, ROWS x COLS
    calibration_moment: torch.Tensor  # E[x x^T] of the calibration set, preprocessed basis, COLS x COLS


def benchmark_layer(exp_index: int, model_dir: Path = MODEL_DIR) -> BenchmarkLayer:
    tensor_name = DEFAULT_TENSORS[exp_index]
    signs = experiment_signs(exp_index)
    weight = apply_fixed_preprocessing(load_weight_slice(model_dir, tensor_name), signs)
    return BenchmarkLayer(exp_index, tensor_name, experiment_name(tensor_name), weight,
                          calibration_second_moment(exp_index))
