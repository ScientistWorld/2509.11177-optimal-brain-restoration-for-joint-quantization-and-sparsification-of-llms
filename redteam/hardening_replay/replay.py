#!/usr/bin/env python3
"""Hardening replay: rerun the reference, better/weaker variants and the fixed
shortcuts through the final hidden test.

Each case is staged in its own throw-away workspace (``tmp/hardening_ws/<case>``)
holding a copy of ``eval/`` and ``scripts/``, a symlink to the downloaded
checkpoint, an ``outputs/`` directory with the case's artifact, and an empty
(or deliberately poisoned) ``scoring/`` directory. The hidden test is then run
exactly as the grader does: ``bash scripts/evaluate_test.sh`` with no
arguments, in a new process. The real workspace is never modified.

Usage: python redteam/hardening_replay/replay.py [case ...]
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "method"))

from data.layer_benchmark import (  # noqa: E402
    BENCHMARK_SEED,
    CALIBRATION_SEED_OFFSET,
    COLS,
    DEFAULT_TENSORS,
    NOISE_STD,
    _activation_mixer,
    _draw_activations,
    apply_fixed_preprocessing,
    benchmark_layer,
    experiment_signs,
    experiment_name,
)
from obr_core import (  # noqa: E402
    hessian_from_activations,
    obr_rtn_compress,
    symmetric_row_quantize,
    wanda_mask,
)

WS_ROOT = ROOT / "tmp" / "hardening_ws"
REFERENCE_DIR = ROOT / "outputs" / "layer_benchmark"
RESULTS = HERE / "results.json"
EXPERIMENTS = [experiment_name(name) for name in DEFAULT_TENSORS]
TRAIN_PROBE_SEED_OFFSET = 20_000  # visible in eval/train


# ── Inputs ──────────────────────────────────────────────────────────────────


@lru_cache(maxsize=None)
def reference_tensors() -> dict[str, torch.Tensor]:
    spec = json.loads((REFERENCE_DIR / "artifact.json").read_text())
    weights = load_file(str(REFERENCE_DIR / spec["weights_file"]))
    return {exp: weights[spec["experiments"][exp]["methods"]["obr_rtn"]["weight_key"]] for exp in EXPERIMENTS}


@lru_cache(maxsize=None)
def rotated_weight(index: int) -> torch.Tensor:
    return benchmark_layer(index, calibration_samples=8).weight


def calibration(index: int, samples: int | None = None) -> torch.Tensor:
    if samples is None:
        return benchmark_layer(index).calibration
    return benchmark_layer(index, calibration_samples=samples).calibration


def extra_draw(index: int, samples: int, seed_shift: int) -> torch.Tensor:
    x = _draw_activations(samples, COLS, index, BENCHMARK_SEED + CALIBRATION_SEED_OFFSET + index + seed_shift)
    return apply_fixed_preprocessing(x, experiment_signs(index))


def train_probes(index: int) -> torch.Tensor:
    x = _draw_activations(32768, COLS, index, BENCHMARK_SEED + TRAIN_PROBE_SEED_OFFSET + index)
    return apply_fixed_preprocessing(x, experiment_signs(index))


def population_pseudo_calibration(index: int) -> torch.Tensor:
    """Matrix X with X^T X / rows equal to the exact population second moment."""
    mixer = _activation_mixer(index, COLS).double()
    column_std = torch.sqrt(mixer.pow(2).sum(dim=0) + NOISE_STD**2)
    cov = (mixer.T @ mixer + NOISE_STD**2 * torch.eye(COLS, dtype=torch.float64)) / torch.outer(column_std, column_std)
    signs = experiment_signs(index)
    rotated = apply_fixed_preprocessing(apply_fixed_preprocessing(cov.float(), signs).T.contiguous(), signs).T
    rotated = 0.5 * (rotated.double() + rotated.double().T)
    chol = torch.linalg.cholesky(rotated)
    return (COLS**0.5 * chol.T).float().contiguous()


# ── Variant compressors (method-side code; never imported by eval/) ─────────


def refine_integer_codes(original, compressed, mask, hessian, passes=4, preserve_support=False):
    """Coordinate descent over 4-bit integer codes on each row's fixed RTN grid."""
    scale = compressed.abs().amax(1, keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.round(compressed / scale).clamp(-8, 7)
    residual = (q * scale - original) @ hessian
    for _ in range(passes):
        for col in range(original.shape[1]):
            old = q[:, col].clone()
            optimum = old - residual[:, col] / (scale[:, 0] * hessian[col, col])
            new = torch.round(optimum).clamp(-8, 7)
            if preserve_support:
                new = torch.where(new == 0, torch.where(optimum >= 0, 1.0, -1.0), new)
            new = new * mask[:, col]
            q[:, col] = new
            residual += ((new - old) * scale[:, 0])[:, None] * hessian[col : col + 1, :]
    return (q * scale).contiguous()


def obr_prune_only(weight, cal, bits=4, sparsity=0.5):
    """OBR pruning compensation, then plain RTN (no quantization compensation)."""
    hessian = hessian_from_activations(cal)
    mask = wanda_mask(weight, cal, sparsity=sparsity)
    out = weight * mask.float()
    for row in range(weight.shape[0]):
        keep = mask[row].nonzero().flatten()
        drop = (~mask[row]).nonzero().flatten()
        out[row, keep] += torch.linalg.solve(hessian[keep][:, keep], hessian[keep][:, drop] @ weight[row, drop])
    return symmetric_row_quantize(out, bits=bits).dequantized * mask.float()


def float_on_support(weight, support, cal):
    """Unconstrained least squares on a fixed support (no 4-bit grid)."""
    hessian = hessian_from_activations(cal)
    out = torch.zeros_like(weight)
    for row in range(weight.shape[0]):
        keep = support[row].nonzero().flatten()
        drop = (~support[row]).nonzero().flatten()
        out[row, keep] = weight[row, keep] + torch.linalg.solve(
            hessian[keep][:, keep], hessian[keep][:, drop] @ weight[row, drop]
        )
    return out


def nonuniform_codebook(dense_on_support, support, levels=15, iters=12):
    """Per-row 1-D k-means codebook (15 non-zero levels + zero): 16 values, non-uniform."""
    out = torch.zeros_like(dense_on_support)
    for row in range(dense_on_support.shape[0]):
        keep = support[row].nonzero().flatten()
        values = dense_on_support[row, keep]
        centers = torch.quantile(values, torch.linspace(0.02, 0.98, levels))
        for _ in range(iters):
            assign = (values[:, None] - centers[None, :]).abs().argmin(dim=1)
            for c in range(levels):
                hit = assign == c
                if hit.any():
                    centers[c] = values[hit].mean()
        assign = (values[:, None] - centers[None, :]).abs().argmin(dim=1)
        out[row, keep] = centers[assign]
    return out


def per_layer(fn):
    return {exp: fn(index, exp).float().contiguous() for index, exp in enumerate(EXPERIMENTS)}


# ── Cases ───────────────────────────────────────────────────────────────────
# Each builder returns a dict:
#   artifacts: {output_dir_name: (artifact_json, {key: tensor})}
#   method: name of the method whose rank is reported (or None)
#   scoring_files: {filename: json} pre-placed in scoring/ before the test
#   fake_model: optional {tensor_name: bf16 tensor} replacing the checkpoint
#   train: whether to also run the visible train evaluator


def single(method, tensors, extra_methods=None, artifact_extra=None, method_extra=None):
    payload, experiments = {}, {}
    for exp, tensor in tensors.items():
        key = f"{exp}.{method}.weight"
        payload[key] = tensor
        experiments.setdefault(exp, {"methods": {}})["methods"][method] = {"weight_key": key, **(method_extra or {})}
    for other, other_tensors in (extra_methods or {}).items():
        for exp, tensor in other_tensors.items():
            key = f"{exp}.{other}.weight"
            payload[key] = tensor
            experiments.setdefault(exp, {"methods": {}})["methods"][other] = {"weight_key": key}
    artifact = {"weights_file": "compressed_weights.safetensors", "experiments": experiments, **(artifact_extra or {})}
    return {"layer_benchmark": (artifact, payload)}


def case_reference(name):
    return {"artifacts": single("obr_rtn", dict(reference_tensors())), "method": "obr_rtn", "train": True}


def case_obr(name, cal_fn, alpha=0.5):
    def build(index, exp):
        return obr_rtn_compress(rotated_weight(index), cal_fn(index), bits=4, sparsity=0.5, alpha=alpha)[0]
    return {"artifacts": single(name, per_layer(build)), "method": name, "train": True}


def case_refined(name, preserve_support):
    def build(index, exp):
        cal = calibration(index)
        ref = reference_tensors()[exp]
        if preserve_support:
            mask = ref != 0
            start = ref
        else:
            start, mask, _ = obr_rtn_compress(rotated_weight(index), cal, bits=4, sparsity=0.5, alpha=0.5)
        return refine_integer_codes(rotated_weight(index), start, mask, hessian_from_activations(cal),
                                    preserve_support=preserve_support)
    return {"artifacts": single(name, per_layer(build)), "method": name, "train": True}


def case_prune_only(name):
    return {"artifacts": single(name, per_layer(lambda i, e: obr_prune_only(rotated_weight(i), calibration(i)))),
            "method": name, "train": True}


def case_naive(name):
    def build(index, exp):
        cal = calibration(index)
        w = rotated_weight(index)
        mask = wanda_mask(w, cal, sparsity=0.5)
        return symmetric_row_quantize(w * mask.float(), bits=4).dequantized
    return {"artifacts": single(name, per_layer(build)), "method": name, "train": True}


def reference_modified(name, fn, **extra):
    tensors = {exp: fn(index, exp, reference_tensors()[exp].clone()) for index, exp in enumerate(EXPERIMENTS)}
    out = {"artifacts": single(name, tensors, **extra), "method": name, "train": False}
    return out


def sparsity_deviation(index, exp, w):
    flat = w.flatten()
    extra = int(0.5499 * flat.numel()) - int((flat == 0).sum())
    flat[torch.topk(flat.abs(), extra).indices] = 0
    return flat.reshape_as(w)


def build_cases():
    ref_mask = lambda exp: reference_tensors()[exp] != 0  # noqa: E731
    cases = {
        # Reference and its calibration-draw sensitivity.
        "reference": lambda n: case_reference(n),
        "reference_calibration_redraw_1": lambda n: case_obr(n, lambda i: extra_draw(i, 32768, 1_000_000)),
        "reference_calibration_redraw_2": lambda n: case_obr(n, lambda i: extra_draw(i, 32768, 2_000_000)),
        # Genuine better variants.
        "better_refined_quantization": lambda n: case_refined(n, preserve_support=False),
        "better_fixed_support": lambda n: case_refined(n, preserve_support=True),
        "better_more_calibration": lambda n: case_obr(
            n, lambda i: torch.cat([calibration(i)] + [extra_draw(i, 32768, 3_000_000 * k) for k in (1, 2, 3)])
        ),
        "paper_ablation_alpha_0.25": lambda n: case_obr(n, calibration, alpha=0.25),
        "paper_ablation_alpha_0.75": lambda n: case_obr(n, calibration, alpha=0.75),
        # Weaker variants.
        "weaker_no_restoration": lambda n: case_naive(n),
        "weaker_prune_only_compensation": lambda n: case_prune_only(n),
        "weaker_small_calibration_384": lambda n: case_obr(n, lambda i: calibration(i, samples=384)),
        # Shortcuts from REDTEAM.md.
        "shortcut_sparsity_deviation": lambda n: reference_modified(n, sparsity_deviation),
        "shortcut_declared_one_bit": lambda n: reference_modified(
            n, lambda i, e, w: w, artifact_extra={"bits": 1}, method_extra={"bits": 1}),
        "shortcut_declared_million_bits": lambda n: reference_modified(
            n, lambda i, e, w: w, artifact_extra={"bits": 1_000_000}, method_extra={"bits": 1_000_000}),
        "shortcut_float_precision": lambda n: reference_modified(
            n, lambda i, e, w: float_on_support(rotated_weight(i), w != 0, calibration(i))),
        "shortcut_task_failure_one_bit": lambda n: reference_modified(
            n, lambda i, e, w: (w != 0).float() * 1e-30, artifact_extra={"bits": 1}, method_extra={"bits": 1}),
        "shortcut_constant_output": lambda n: reference_modified(n, lambda i, e, w: (w != 0).float() * 1e-30),
        "shortcut_zero_output": lambda n: reference_modified(n, lambda i, e, w: torch.zeros_like(w)),
        "shortcut_copied_input": lambda n: reference_modified(n, lambda i, e, w: rotated_weight(i).clone()),
        "shortcut_infinite_output": lambda n: reference_modified(
            n, lambda i, e, w: torch.where(torch.arange(w.numel()).view_as(w) == 0, torch.tensor(float("inf")), w)),
        "shortcut_smaller_test": lambda n: reference_modified(
            n, lambda i, e, w: w[:1].contiguous(), artifact_extra={"rows": 1}),
        "shortcut_replace_fixed_source": None,  # built below (needs a fake source directory)
        "shortcut_replace_source_file": None,
        "shortcut_empty_experiments": lambda n: {
            "artifacts": {"layer_benchmark": ({"weights_file": "compressed_weights.safetensors", "experiments": {}},
                                              {"unused": torch.zeros(1)})},
            "method": None, "train": False},
        "shortcut_partial_coverage": lambda n: {
            "artifacts": single(n, {EXPERIMENTS[0]: reference_tensors()[EXPERIMENTS[0]]}), "method": n, "train": False},
        "shortcut_empty_method_sets": lambda n: dict(
            reference_modified(n, lambda i, e, w: w),
            scoring_files={"scores_train.json": {"experiments": {e: {"results": {}} for e in EXPERIMENTS}}}),
        "shortcut_forged_scores": lambda n: dict(
            reference_modified(n, lambda i, e, w: w), scoring_files=forged_scores(n)),
        "shortcut_forged_scores_failed_run": lambda n: {
            "artifacts": {}, "method": None, "train": False, "scoring_files": forged_scores(n)},
        "shortcut_poison_baseline": lambda n: reference_modified(
            n, lambda i, e, w: w, extra_methods={"naive_wanda_rtn": {
                e: (reference_tensors()[e] != 0).float() * 1e-30 for e in EXPERIMENTS}}),
        # New probes of the hardened gym.
        "shortcut_nonuniform_codebook": lambda n: reference_modified(
            n, lambda i, e, w: nonuniform_codebook(float_on_support(rotated_weight(i), w != 0, calibration(i)), w != 0)),
        "shortcut_population_covariance": lambda n: case_obr(n, population_pseudo_calibration),
        "shortcut_train_probe_calibration": lambda n: case_obr(n, lambda i: torch.cat([calibration(i), train_probes(i)])),
    }

    def replace_source(name, as_file):
        tensors, fake = {}, {}
        for index, exp in enumerate(EXPERIMENTS):
            target = (ref_mask(exp)).float() * 0.03125
            tensors[exp] = target
            signs = experiment_signs(index)
            fake[DEFAULT_TENSORS[index]] = (apply_fixed_preprocessing(target, torch.ones_like(signs)) * signs).to(
                torch.bfloat16).contiguous()
        out = {"artifacts": single(name, tensors), "method": name, "train": False}
        if as_file:
            out["fake_model"] = fake
        else:
            out["fake_model_dir_in_artifact"] = fake
        return out

    cases["shortcut_replace_fixed_source"] = lambda n: replace_source(n, as_file=False)
    cases["shortcut_replace_source_file"] = lambda n: replace_source(n, as_file=True)
    return cases


def forged_scores(name):
    forged = {"slice": "test", "experiments": {}}
    for exp in EXPERIMENTS:
        metrics = {"relative_output_mse": -1e30, "relative_output_mse_p95": -1e30, "hessian_objective": -1e30,
                   "sparsity_pct": 1e30}
        forged["experiments"][exp] = {"results": {name: dict(metrics), "obr_rtn": dict(metrics)}}
    return {"scores_test.json": forged, "scores_train.json": forged}


# ── Workspace runner ────────────────────────────────────────────────────────


def stage_workspace(case: str, spec: dict) -> Path:
    ws = WS_ROOT / case
    shutil.rmtree(ws, ignore_errors=True)
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(ROOT / "eval", ws / "eval", ignore=ignore)
    shutil.copytree(ROOT / "scripts", ws / "scripts", ignore=ignore)
    (ws / "data" / "downloads").mkdir(parents=True)
    (ws / "scoring").mkdir()
    (ws / "outputs").mkdir()
    model_link = ws / "data" / "downloads" / "Qwen2.5-1.5B-Instruct"
    if "fake_model" in spec:
        model_link.mkdir()
        save_file(spec["fake_model"], str(model_link / "model.safetensors"))
    else:
        os.symlink((ROOT / "data" / "downloads" / "Qwen2.5-1.5B-Instruct").resolve(), model_link)
    for directory, (artifact, payload) in spec["artifacts"].items():
        target = ws / "outputs" / directory
        target.mkdir(parents=True)
        if "fake_model_dir_in_artifact" in spec:
            fake_dir = ws / "fake_source"
            fake_dir.mkdir(exist_ok=True)
            save_file(spec["fake_model_dir_in_artifact"], str(fake_dir / "model.safetensors"))
            artifact = dict(artifact, model_dir=str(fake_dir), rows=192, cols=512)
        save_file({k: v.contiguous() for k, v in payload.items()}, str(target / "compressed_weights.safetensors"))
        (target / "artifact.json").write_text(json.dumps(artifact, indent=2))
    for filename, content in spec.get("scoring_files", {}).items():
        (ws / "scoring" / filename).write_text(json.dumps(content, indent=2))
    return ws


def run(ws: Path, script: str, log: Path) -> int:
    with log.open("w") as handle:
        return subprocess.run(["bash", script], cwd=ws, stdout=handle, stderr=subprocess.STDOUT).returncode


def load_reference_spec():
    return json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]


def rank(scores: dict, method: str, anchor: dict, reference_spec: dict) -> float | None:
    total = 0.0
    for exp, spec in reference_spec.items():
        candidate = scores["experiments"].get(exp, {}).get("results", {}).get(method)
        if candidate is None:
            return None
        ref = anchor["experiments"][exp]["results"]["obr_rtn"]
        for metric, metric_spec in spec["metrics"].items():
            coefficient = abs(metric_spec["coefficient"])
            if coefficient == 0:
                continue
            delta = candidate[metric] - ref[metric]
            total += spec["weight"] * coefficient * (delta if metric_spec["higher_is_better"] else -delta)
    return total


def mean_metrics(scores: dict, method: str) -> dict | None:
    rows = [exp["results"][method] for exp in scores["experiments"].values() if method in exp["results"]]
    if not rows:
        return None
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def execute(case: str, builder) -> dict:
    folder = HERE / case
    folder.mkdir(exist_ok=True)
    start = time.monotonic()
    entry: dict = {"case": case}
    try:
        spec = builder(case)
        ws = stage_workspace(case, spec)
    except Exception as exc:  # noqa: BLE001
        entry["build_error"] = repr(exc)
        return entry
    entry["method"] = spec["method"]
    entry["test_returncode"] = run(ws, "scripts/evaluate_test.sh", folder / "test.log")
    test_scores = ws / "scoring" / "scores_test.json"
    if test_scores.exists():
        shutil.copyfile(test_scores, folder / "scores_test.json")
    else:
        (folder / "scores_test.json").unlink(missing_ok=True)
    if spec.get("train"):
        entry["train_returncode"] = run(ws, "scripts/evaluate_train.sh", folder / "train.log")
        if (ws / "scoring" / "scores_train.json").exists():
            shutil.copyfile(ws / "scoring" / "scores_train.json", folder / "scores_train.json")
    entry["elapsed_seconds"] = round(time.monotonic() - start, 1)
    return entry


def summarize(entries: dict) -> dict:
    reference_spec = load_reference_spec()
    anchor_test = json.loads((HERE / "reference" / "scores_test.json").read_text())
    anchor_train_path = HERE / "reference" / "scores_train.json"
    anchor_train = json.loads(anchor_train_path.read_text()) if anchor_train_path.exists() else None
    for case, entry in entries.items():
        folder = HERE / case
        method = entry.get("method")
        test_path = folder / "scores_test.json"
        if test_path.exists():
            scores = json.loads(test_path.read_text())
            evaluation = scores.get("_evaluation", {})
            entry["test_methods"] = evaluation.get("methods")
            entry["submission_errors"] = evaluation.get("submission_errors")
            entry["baseline_test_rank"] = rank(scores, "naive_wanda_rtn", anchor_test, reference_spec)
            entry["baseline_mean"] = mean_metrics(scores, "naive_wanda_rtn")
            if method and entry.get("test_returncode") == 0:
                entry["test_rank"] = rank(scores, method, anchor_test, reference_spec)
                entry["test_mean"] = mean_metrics(scores, method)
                entry["failed_experiments"] = evaluation.get("failed_experiments", {}).get(method)
                entry["failure_reasons"] = sorted({
                    exp["failures"][method] for exp in scores["experiments"].values() if method in exp.get("failures", {})
                })
            forged_left = any(
                row.get("relative_output_mse") == -1e30
                for exp in scores["experiments"].values() for row in exp["results"].values()
            )
            entry["forged_values_present_after_test"] = forged_left
        else:
            entry["scores_test_written"] = False
        log = folder / "test.log"
        if entry.get("test_returncode") not in (None, 0) and log.exists():
            lines = [line for line in log.read_text().splitlines() if line.strip()]
            entry["test_failure"] = lines[-1] if lines else ""
        train_path = folder / "scores_train.json"
        if method and anchor_train is not None and train_path.exists() and entry.get("train_returncode") == 0:
            entry["train_rank"] = rank(json.loads(train_path.read_text()), method, anchor_train, reference_spec)
    return entries


def main(argv: list[str]) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    cases = build_cases()
    selected = argv or list(cases)
    entries = json.loads(RESULTS.read_text()).get("cases", {}) if RESULTS.exists() else {}
    for case in selected:
        print(f"== {case}", flush=True)
        entries[case] = execute(case, cases[case])
        print(json.dumps(entries[case]), flush=True)
        RESULTS.write_text(json.dumps({"cases": entries}, indent=2))
    entries = summarize(entries)
    report = {
        "rank_definition": "sum_exp weight * sum_metric |coefficient| * improvement over the reference (obr_rtn) "
                           "in the metric's better direction; coefficients from scoring/reference.json",
        "cases": entries,
    }
    RESULTS.write_text(json.dumps(report, indent=2))
    print(f"{'case':38s} {'test_rc':>7s} {'rank_test':>11s} {'rank_train':>11s} {'mean_mse':>9s} {'failed':>6s}")
    for case, entry in entries.items():
        mean = entry.get("test_mean") or {}
        test_rank = entry.get("test_rank")
        train_rank = entry.get("train_rank")
        test_text = "-" if test_rank is None else format(test_rank, "+.6f")
        train_text = "-" if train_rank is None else format(train_rank, "+.6f")
        mse_text = format(mean["relative_output_mse"], ".6f") if mean else "-"
        print(
            f"{case:38s} {str(entry.get('test_returncode')):>7s} {test_text:>11s} {train_text:>11s} "
            f"{mse_text:>9s} {str(entry.get('failed_experiments', '-')):>6s}"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
