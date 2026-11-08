#!/usr/bin/env python3
"""Held-out test evaluator for the compressed-layer benchmark.

Everything on the comparison side is fixed in this file: the source weight
slices (SHA-256 verified), the orthogonal preprocessing, the activation
distribution, the held-out probe draw, the operating point (at least 50%
zeros and a per-row uniform grid of at most 16 levels including zero), the
comparison baseline, and the failure floor.

Submissions are discovered from every ``outputs/*/artifact.json``. From an
artifact only ``weights_file`` and each ``experiments.<exp>.methods.<name>.
weight_key`` are read; every other field (model paths, shapes, seeds, bit
widths, scores) is ignored. A method that is missing an experiment, writes a
tensor of the wrong shape, non-finite values, too few zeros, or values off a
16-level per-row grid is scored at the failure floor (the score of an all-zero
layer) for that experiment, and reconstruction metrics are capped at that
floor. A tensor that passes is scored after projection onto its validated
grid (``step_r * k`` with integer codes), so deviations inside the grid
tolerance carry no information into the score.

The activation generator below exists only in this directory. The public
calibration statistic in ``data/calibration/`` and the visible train-probe
statistic in ``eval/train/`` are produced from it by
``build_public_statistics.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

SLICE = "test"
REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_FILE = REPO_ROOT / "data" / "downloads" / "Qwen2.5-1.5B-Instruct" / "model.safetensors"
OUTPUTS_DIR = REPO_ROOT / "outputs"
CANONICAL_OUTPUT = "layer_benchmark"
DEFAULT_SCORES = REPO_ROOT / "scoring" / "scores_test.json"

ROWS, COLS = 192, 512
BENCHMARK_SEED = 2509
LATENT_DIM = 32
NOISE_STD = 0.35
ROTATION_SEED_OFFSET = 10_000
CALIBRATION_SEED_OFFSET = 40_000
CALIBRATION_SAMPLES = 32768
PROBE_SEED_OFFSET = 7_771_903
PROBE_SAMPLES = 32768
HESSIAN_DAMP = 0.01
MIN_ZERO_FRACTION = 0.5
MAX_GRID_LEVELS = 16
GRID_TOLERANCE = 1e-3
BASELINE_NAME = "naive_wanda_rtn"
BASELINE_BITS = 4

EXPERIMENTS = [
    ("qwen25_15b_layer_reconstruction_q_proj", "model.layers.0.self_attn.q_proj.weight",
     "39aea3e8e76834db107cf43469f70ff77e1a69c857620d733b74b18d3ebeebd0"),
    ("qwen25_15b_layer_reconstruction_k_proj", "model.layers.0.self_attn.k_proj.weight",
     "13bb8f731b72e0fed50386a8c61016258a854f48621dea18b4b3fd800ca7962a"),
    ("qwen25_15b_layer_reconstruction_v_proj", "model.layers.0.self_attn.v_proj.weight",
     "a01e7806bbaf04c877881024a6c4bd39a2e447cf48bd2bf020ed83dc64817c84"),
    ("qwen25_15b_layer_reconstruction_o_proj", "model.layers.0.self_attn.o_proj.weight",
     "a9c9a4e492b1f1a6242a025675809f2d27481babce0451fc62e03e085ddad0ce"),
    ("qwen25_15b_layer_reconstruction_gate_proj", "model.layers.0.mlp.gate_proj.weight",
     "ac5439cd4bf9a00c4aff976458705bb40e4d6470f2741a30ecbddb1f578d4765"),
    ("qwen25_15b_layer_reconstruction_up_proj", "model.layers.0.mlp.up_proj.weight",
     "01a8fa651a4e9f0ef1b6e14c63b8c1a934e5a1a727a55f3df62b742949806e95"),
    ("qwen25_15b_layer_reconstruction_down_proj", "model.layers.0.mlp.down_proj.weight",
     "a56eb05080aedd58a2256b59a6336500f17026cf5da99e37d6f986a4efe8b0e0"),
]
RECONSTRUCTION_METRICS = ("relative_output_mse", "relative_output_mse_p95", "hessian_objective")


class FatalEvaluationError(RuntimeError):
    """The fixed ground truth is unavailable or has been altered."""


# ── Fixed ground truth ──────────────────────────────────────────────────────


def read_source_slice(tensor_name: str, expected_sha256: str) -> torch.Tensor:
    if not MODEL_FILE.is_file():
        raise FatalEvaluationError(f"source checkpoint missing: {MODEL_FILE} (run scripts/download.sh)")
    try:
        with open(MODEL_FILE, "rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_len))
            info = header[tensor_name]
            full_rows, full_cols = info["shape"]
            if info["dtype"] != "BF16" or full_rows < ROWS or full_cols < COLS:
                raise FatalEvaluationError(f"{tensor_name}: unexpected dtype/shape {info['dtype']} {info['shape']}")
            base = 8 + header_len + info["data_offsets"][0]
            raw = bytearray()
            for row in range(ROWS):
                handle.seek(base + row * full_cols * 2)
                raw += handle.read(COLS * 2)
    except FatalEvaluationError:
        raise
    except Exception as exc:  # noqa: BLE001 - any parse failure means the ground truth is unusable
        raise FatalEvaluationError(f"cannot read {tensor_name} from {MODEL_FILE}: {exc}") from exc
    digest = hashlib.sha256(bytes(raw)).hexdigest()
    if digest != expected_sha256:
        raise FatalEvaluationError(f"{tensor_name}: source slice hash {digest} != fixed {expected_sha256}")
    return torch.frombuffer(raw, dtype=torch.bfloat16).reshape(ROWS, COLS).float()


def draw_activations(samples: int, exp_index: int, sample_seed: int) -> torch.Tensor:
    mixer_gen = torch.Generator(device="cpu").manual_seed(BENCHMARK_SEED + exp_index)
    mixer = torch.randn(LATENT_DIM, COLS, generator=mixer_gen) / (LATENT_DIM**0.5)
    column_std = torch.sqrt(mixer.pow(2).sum(dim=0) + NOISE_STD**2)
    gen = torch.Generator(device="cpu").manual_seed(sample_seed)
    latent = torch.randn(samples, LATENT_DIM, generator=gen)
    noise = torch.randn(samples, COLS, generator=gen)
    return ((latent @ mixer + NOISE_STD * noise) / column_std).contiguous()


def rotation_signs(exp_index: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(BENCHMARK_SEED + ROTATION_SEED_OFFSET + exp_index)
    signs = torch.randint(0, 2, (COLS,), generator=gen, dtype=torch.int8).float()
    return signs.mul_(2.0).sub_(1.0)


def rotate(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Right-multiply by diag(signs) and the normalized Walsh-Hadamard matrix."""
    y = (x.float() * signs).contiguous().view(-1, COLS)
    h = 1
    while h < COLS:
        y = y.view(-1, COLS // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.view(-1, COLS)
        h *= 2
    return (y / (COLS**0.5)).view_as(x)


def second_moment(x: torch.Tensor) -> torch.Tensor:
    moment = torch.zeros(COLS, COLS, dtype=torch.float64)
    for start in range(0, x.shape[0], 4096):
        chunk = x[start : start + 4096].double()
        moment += chunk.T @ chunk
    return moment / x.shape[0]


def calibration_second_moment(exp_index: int, signs: torch.Tensor) -> torch.Tensor:
    """float64 E[x x^T] of the fixed calibration set in the preprocessed basis."""
    calibration = rotate(
        draw_activations(CALIBRATION_SAMPLES, exp_index, BENCHMARK_SEED + CALIBRATION_SEED_OFFSET + exp_index), signs
    )
    return second_moment(calibration)


def wanda_rtn_baseline(weight: torch.Tensor, calibration_mean_square: torch.Tensor) -> torch.Tensor:
    """Fixed comparison baseline: WANDA mask at 50% per row, then per-row symmetric 4-bit RTN.

    ``calibration_mean_square`` is the float32 diagonal of the calibration
    second moment, the same vector a method reads from the public statistic.
    """
    w = weight.float()
    activation_scale = torch.sqrt(calibration_mean_square.float().clamp_min(1e-12))
    metric = w.abs() * activation_scale.view(1, -1)
    prune_idx = torch.topk(metric, int(COLS * MIN_ZERO_FRACTION), dim=1, largest=False).indices
    mask = torch.ones_like(w, dtype=torch.bool)
    mask.scatter_(1, prune_idx, False)
    pruned = w * mask.float()
    maxq = float(2 ** (BASELINE_BITS - 1) - 1)
    scale = pruned.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / maxq
    return torch.clamp(torch.round(pruned / scale), -maxq - 1, maxq) * scale


# ── Operating-point checks ──────────────────────────────────────────────────


def grid_projection(compressed: torch.Tensor) -> tuple[torch.Tensor | None, str | None]:
    """Check the per-row 4-bit grid and return the tensor projected onto it.

    A row passes if, for some m in 1..15, every value is step * k with
    step = (smallest nonzero |value|) / m, integer k (within GRID_TOLERANCE of
    a grid step), and the codes together with 0 span at most 16 levels. The
    returned float64 tensor replaces each value by step * k on the coarsest
    passing grid of its row: what a per-row scale plus 4-bit codes can store.
    """
    values = compressed.double()
    rows = values.shape[0]
    nonzero = values != 0
    empty = ~nonzero.any(dim=1)
    smallest = values.abs().masked_fill(~nonzero, float("inf")).min(dim=1).values
    smallest = torch.where(empty, torch.ones_like(smallest), smallest)
    multiples = torch.arange(1, MAX_GRID_LEVELS, dtype=torch.float64)
    codes = values.unsqueeze(0) * multiples.view(-1, 1, 1) / smallest.view(1, -1, 1)
    rounded = torch.round(codes)
    on_grid = ((codes - rounded).abs() <= GRID_TOLERANCE) | ~nonzero.unsqueeze(0)
    integral = on_grid.all(dim=2)
    rounded = rounded.masked_fill(~nonzero.unsqueeze(0), 0.0)
    span = rounded.amax(dim=2).clamp_min(0.0) - rounded.amin(dim=2).clamp_max(0.0) + 1.0
    passing = integral & (span <= MAX_GRID_LEVELS)
    row_ok = passing.any(dim=0) | empty
    if not bool(row_ok.all()):
        bad_rows = (~row_ok).nonzero().flatten()
        return None, (
            f"{bad_rows.numel()} row(s) (first: {int(bad_rows[0])}) are not on a per-row uniform grid "
            f"with at most {MAX_GRID_LEVELS} levels including zero (4-bit weights)"
        )
    count = multiples.numel()
    candidates = torch.arange(count).view(-1, 1).expand(count, rows)
    first = torch.where(passing, candidates, torch.full_like(candidates, count)).amin(dim=0).clamp_max(count - 1)
    step = smallest / multiples[first]
    projected = rounded[first, torch.arange(rows)] * step.view(-1, 1)
    projected[empty] = 0.0
    return projected, None


def reconstruction_metrics(original: torch.Tensor, compressed: torch.Tensor, moment: torch.Tensor,
                           hessian: torch.Tensor) -> dict[str, float]:
    diff = compressed.double() - original
    row_error = ((diff @ moment) * diff).sum(dim=1)
    row_energy = ((original @ moment) * original).sum(dim=1)
    row_relative = row_error / row_energy.clamp_min(1e-12)
    return {
        "relative_output_mse": float(row_error.sum() / row_energy.sum().clamp_min(1e-12)),
        "relative_output_mse_p95": float(torch.quantile(row_relative, 0.95)),
        "hessian_objective": float(((diff @ hessian) * diff).sum() / ROWS),
    }


def score_tensor(tensor, original: torch.Tensor, moment: torch.Tensor, hessian: torch.Tensor,
                 floor: dict[str, float]) -> tuple[dict[str, float], str | None]:
    if tensor is None:
        return dict(floor), "no compressed tensor for this experiment"
    if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != (ROWS, COLS):
        shape = tuple(tensor.shape) if isinstance(tensor, torch.Tensor) else type(tensor).__name__
        return dict(floor), f"compressed tensor shape {shape} != fixed {(ROWS, COLS)}"
    if tensor.is_complex():
        return dict(floor), "complex-valued tensor"
    compressed = tensor.float()
    zeros = int((compressed == 0).sum())
    sparsity_pct = 100.0 * zeros / compressed.numel()
    failed = dict(floor, sparsity_pct=sparsity_pct)
    if not bool(torch.isfinite(compressed).all()):
        return failed, "compressed tensor contains non-finite values"
    if zeros < MIN_ZERO_FRACTION * compressed.numel():
        return failed, f"sparsity {sparsity_pct:.3f}% is below the fixed {100 * MIN_ZERO_FRACTION:.0f}% minimum"
    projected, violation = grid_projection(compressed)
    if violation is not None:
        return failed, violation
    metrics = reconstruction_metrics(original, projected, moment, hessian)
    for name in RECONSTRUCTION_METRICS:
        metrics[name] = min(metrics[name], floor[name])
    metrics["sparsity_pct"] = sparsity_pct
    return metrics, None


# ── Submission discovery ────────────────────────────────────────────────────


def discover_submissions() -> tuple[dict[str, dict], list[str], list[str]]:
    """Return {method_name: {"artifact", "load_error", "tensors": {exp: tensor|None}}}, errors, notes."""
    errors: list[str] = []
    notes: list[str] = []
    found: list[tuple[str, str, dict]] = []
    artifact_paths = sorted(
        OUTPUTS_DIR.glob("*/artifact.json"),
        key=lambda path: (path.parent.name != CANONICAL_OUTPUT, path.parent.name),
    )
    for path in artifact_paths:
        rel = str(path.relative_to(REPO_ROOT))
        try:
            spec = json.loads(path.read_text())
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{rel}: unreadable artifact ({exc})")
            continue
        experiments = spec.get("experiments") if isinstance(spec, dict) else None
        if not isinstance(experiments, dict):
            errors.append(f"{rel}: no 'experiments' mapping")
            continue
        weights, load_error = {}, None
        weights_file = spec.get("weights_file")
        if not isinstance(weights_file, str) or not weights_file or Path(weights_file).name != weights_file:
            load_error = "weights_file must be a plain file name inside the artifact directory"
        else:
            try:
                weights = load_file(str(path.parent / weights_file), device="cpu")
            except Exception as exc:  # noqa: BLE001
                load_error = f"cannot load {weights_file}: {exc}"
        per_method: dict[str, dict] = {}
        for exp_name, exp_spec in experiments.items():
            methods = exp_spec.get("methods") if isinstance(exp_spec, dict) else None
            if not isinstance(methods, dict):
                continue
            for method_name, method_spec in methods.items():
                if not isinstance(method_name, str) or not method_name or method_name.startswith("_"):
                    continue
                if method_name == BASELINE_NAME:
                    notes.append(f"{rel}: ignored submitted '{BASELINE_NAME}'; the evaluator computes the fixed baseline")
                    continue
                key = method_spec.get("weight_key") if isinstance(method_spec, dict) else None
                entry = per_method.setdefault(method_name, {"artifact": rel, "load_error": load_error, "tensors": {}})
                entry["tensors"][exp_name] = weights.get(key) if isinstance(key, str) else None
        if not per_method:
            errors.append(f"{rel}: lists no methods")
        found.extend((path.parent.name, name, entry) for name, entry in per_method.items())

    submissions: dict[str, dict] = {}
    for directory, name, entry in found:
        display = name if name not in submissions else f"{name}@{directory}"
        if display in submissions:
            errors.append(f"duplicate method name {display}; skipped")
            continue
        submissions[display] = entry
    return submissions, errors, notes


# ── Main ────────────────────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    args = parser.parse_args()
    scores_path = args.scores if args.scores.is_absolute() else Path.cwd() / args.scores
    # Never leave a stale or pre-placed score file behind if anything below fails.
    scores_path.unlink(missing_ok=True)

    try:
        sources = [read_source_slice(tensor_name, digest) for _, tensor_name, digest in EXPERIMENTS]
    except FatalEvaluationError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 2

    submissions, submission_errors, notes = discover_submissions()
    scores: dict = {"slice": SLICE, "experiments": {}}
    failure_counts = {name: 0 for name in submissions}

    for index, (exp_name, _, _) in enumerate(EXPERIMENTS):
        signs = rotation_signs(index)
        original = rotate(sources[index], signs)
        probes = rotate(draw_activations(PROBE_SAMPLES, index, BENCHMARK_SEED + PROBE_SEED_OFFSET + index), signs)
        moment = second_moment(probes)
        del probes
        hessian = 2.0 * moment
        hessian += HESSIAN_DAMP * torch.diag(hessian).mean() * torch.eye(COLS, dtype=torch.float64)
        original64 = original.double()
        floor = {
            "relative_output_mse": 1.0,
            "relative_output_mse_p95": 1.0,
            "hessian_objective": float(((original64 @ hessian) * original64).sum() / ROWS),
            "sparsity_pct": 100.0,
        }

        calibration_mean_square = calibration_second_moment(index, signs).diagonal().float()
        baseline_metrics, baseline_failure = score_tensor(
            wanda_rtn_baseline(original, calibration_mean_square), original64, moment, hessian, floor
        )
        if baseline_failure is not None:
            print(f"FATAL: fixed baseline failed its own checks on {exp_name}: {baseline_failure}", file=sys.stderr)
            return 2

        results = {BASELINE_NAME: baseline_metrics}
        failures: dict[str, str] = {}
        for name in sorted(submissions):
            entry = submissions[name]
            if entry["load_error"] is not None:
                metrics, failure = dict(floor), entry["load_error"]
            else:
                metrics, failure = score_tensor(entry["tensors"].get(exp_name), original64, moment, hessian, floor)
            results[name] = metrics
            if failure is not None:
                failures[name] = failure
                failure_counts[name] += 1
        scores["experiments"][exp_name] = {"slice": SLICE, "results": results, "failures": failures}

    scores["_evaluation"] = {
        "probe_samples_per_experiment": PROBE_SAMPLES,
        "operating_point": {
            "min_sparsity_pct": 100 * MIN_ZERO_FRACTION,
            "max_levels_per_row": MAX_GRID_LEVELS,
            "shape": [ROWS, COLS],
        },
        "baseline": f"{BASELINE_NAME} is computed by the evaluator",
        "failure_floor": "a failed experiment scores as an all-zero layer; reconstruction metrics are capped there",
        "grid_projection": "passing tensors are scored after projection onto their validated per-row 4-bit grid",
        "methods": sorted(submissions),
        "failed_experiments": failure_counts,
        "submission_errors": submission_errors,
        "notes": notes,
    }
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2))

    print(f"{'method':32s} {'mean_rel_mse':>13s} {'mean_p95':>10s} {'mean_hess':>10s} {'sparsity%':>9s} failed")
    for name in [BASELINE_NAME] + sorted(submissions):
        rows = [exp["results"][name] for exp in scores["experiments"].values()]
        mean = {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}
        print(
            f"{name:32s} {mean['relative_output_mse']:13.6f} {mean['relative_output_mse_p95']:10.6f} "
            f"{mean['hessian_objective']:10.6f} {mean['sparsity_pct']:9.3f} {failure_counts.get(name, 0)}"
        )
    for line in submission_errors + notes:
        print(line)
    print(f"wrote {scores_path}")
    if not submissions:
        print("ERROR: no submitted methods found under outputs/*/artifact.json", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
