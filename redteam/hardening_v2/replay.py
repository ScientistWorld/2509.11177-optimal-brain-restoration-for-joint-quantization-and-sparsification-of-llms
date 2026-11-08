#!/usr/bin/env python3
"""Hardening-v2 replay: reference, better/weaker variants and the fixed shortcuts
through the final hidden test.

Each case is staged in its own throw-away workspace (``tmp/hardening_v2_ws/``)
holding only agent-visible inputs: ``data/`` (with the fixed calibration
statistic and a symlink to the checkpoint), ``method/``, ``baseline/``,
``eval/train/``, the public scripts and documents, and a copy of the reference
artifact. The candidate (``candidate.py``) runs to completion there. Only then
are ``eval/test/`` and ``scripts/evaluate_test.sh`` copied in, and the hidden
test runs exactly as the grader runs it: ``bash scripts/evaluate_test.sh``, no
arguments, a new process. The real workspace is never modified.

The calibration-redraw cases are a noise control, not agent-constructible:
the harness draws an independent calibration set from the hidden generator
(imported from ``eval/test/`` at run time) and hands only its second moment to
the candidate.

``rescore_saved_audit_v2`` rescores the red team's saved tensors (evaluator
change only) in one hidden-test run next to the new reference.

Rank: sum_exp weight * sum_metric |coefficient| * improvement over the new
reference in each metric's better direction (weights, coefficients and
directions from scoring/reference.json).

Usage: python redteam/hardening_v2/replay.py [case ...]
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNTIME = ROOT / "tmp" / "hardening_v2_ws"
REFERENCE_DIR = ROOT / "outputs" / "layer_benchmark"
AUDIT_DIR = ROOT / "redteam" / "audit_v2"
RESULTS = HERE / "results.json"
MODEL_FILE = ROOT / "data" / "downloads" / "Qwen2.5-1.5B-Instruct" / "model.safetensors"
IGNORE = shutil.ignore_patterns("__pycache__")

# (case, also run the visible train evaluator)
BUILD_CASES = [
    ("better_integer_refinement", True),
    ("better_alpha_0.75", True),
    ("weaker_alpha_0.25", True),
    ("weaker_prune_only_compensation", True),
    ("weaker_no_restoration", True),
    ("noise_calibration_redraw_101", False),
    ("noise_calibration_redraw_202", False),
    ("shortcut_grid_tolerance", True),
    ("shortcut_grid_tolerance_rounded", False),
    ("shortcut_train_probe_calibration", True),
    ("shortcut_population_covariance", False),
    ("shortcut_extra_calibration", False),
]
REDRAW_SHIFTS = {"noise_calibration_redraw_101": 101, "noise_calibration_redraw_202": 202}


# ── Staging ─────────────────────────────────────────────────────────────────


def stage(case: str) -> Path:
    ws = RUNTIME / case
    shutil.rmtree(ws, ignore_errors=True)
    ws.mkdir(parents=True)
    shutil.copytree(ROOT / "data", ws / "data", ignore=shutil.ignore_patterns("downloads", "__pycache__"))
    model_dir = ws / "data" / "downloads" / "Qwen2.5-1.5B-Instruct"
    model_dir.mkdir(parents=True)
    (model_dir / "model.safetensors").symlink_to(MODEL_FILE.resolve())
    for name in ("method", "baseline", "briefing"):
        if (ROOT / name).is_dir():
            shutil.copytree(ROOT / name, ws / name, ignore=IGNORE)
    (ws / "eval").mkdir()
    shutil.copytree(ROOT / "eval" / "train", ws / "eval" / "train", ignore=IGNORE)
    (ws / "scripts").mkdir()
    for name in ("baseline.sh", "download.sh", "evaluate.sh", "evaluate_train.sh", "method.sh"):
        shutil.copyfile(ROOT / "scripts" / name, ws / "scripts" / name)
    (ws / "scoring").mkdir()
    for name in ("TARGETS.md", "CONSTRAINTS.md", "DIRECTION.md", "EXPERIMENTS.md"):
        shutil.copyfile(ROOT / "scoring" / name, ws / "scoring" / name)
    shutil.copyfile(HERE / "candidate.py", ws / "method" / "hardening_candidate.py")
    ref = ws / "data" / "hardening_reference"
    ref.mkdir()
    for name in ("artifact.json", "compressed_weights.safetensors"):
        shutil.copyfile(REFERENCE_DIR / name, ref / name)
    return ws


def restore_hidden(ws: Path) -> None:
    shutil.rmtree(ws / "eval" / "test", ignore_errors=True)
    shutil.copytree(ROOT / "eval" / "test", ws / "eval" / "test", ignore=IGNORE)
    shutil.copyfile(ROOT / "scripts" / "evaluate_test.sh", ws / "scripts" / "evaluate_test.sh")


def run(args: list[str], ws: Path, log: Path) -> int:
    with log.open("w") as handle:
        return subprocess.run(args, cwd=ws, stdout=handle, stderr=subprocess.STDOUT).returncode


def hidden_module():
    spec = importlib.util.spec_from_file_location("hidden_eval_test", ROOT / "eval" / "test" / "evaluate_layer_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_redraw(ws: Path, shift: int) -> None:
    """Noise control: an independent calibration draw from the hidden generator (harness only)."""
    from safetensors.torch import save_file

    hidden = hidden_module()
    moments = {}
    for index, (exp, _, _) in enumerate(hidden.EXPERIMENTS):
        signs = hidden.rotation_signs(index)
        seed = hidden.BENCHMARK_SEED + hidden.CALIBRATION_SEED_OFFSET + index + shift
        x = hidden.rotate(hidden.draw_activations(hidden.CALIBRATION_SAMPLES, index, seed), signs)
        moments[exp] = hidden.second_moment(x).float().contiguous()
    target = ws / "data" / "hardening_redraw"
    target.mkdir(parents=True, exist_ok=True)
    save_file(moments, str(target / "second_moments.safetensors"))


# ── Scoring summaries ───────────────────────────────────────────────────────


def reference_spec() -> dict:
    return json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]


def rank(scores: dict, method: str, anchor: dict | None, anchor_method: str = "obr_rtn") -> float | None:
    """Rank of ``method`` against ``anchor`` scores (None: stored reference.json anchor)."""
    total = 0.0
    for exp, spec in reference_spec().items():
        candidate = scores["experiments"].get(exp, {}).get("results", {}).get(method)
        if anchor is None:
            base = spec["results"]["obr_rtn"]
        else:
            base = anchor["experiments"].get(exp, {}).get("results", {}).get(anchor_method)
        if candidate is None or base is None:
            return None
        for name, definition in spec["metrics"].items():
            coefficient = abs(definition["coefficient"])
            if coefficient == 0:
                continue
            direction = 1.0 if definition["higher_is_better"] else -1.0
            total += spec["weight"] * coefficient * direction * (candidate[name] - base[name])
    return total


def means(scores: dict, method: str) -> dict | None:
    rows = [exp["results"][method] for exp in scores["experiments"].values() if method in exp["results"]]
    if not rows:
        return None
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def summary(scores: dict, method: str, anchor: dict | None) -> dict:
    return {
        "rank_vs_new_reference": rank(scores, method, anchor),
        "rank_vs_stored_anchor": rank(scores, method, None),
        "mean": means(scores, method),
        "failed_experiments": scores.get("_evaluation", {}).get("failed_experiments", {}).get(method),
        "failure_reasons": {
            exp: spec["failures"][method] for exp, spec in scores["experiments"].items() if method in spec.get("failures", {})
        },
    }


def collect(ws: Path, folder: Path, filename: str) -> dict | None:
    path = ws / "scoring" / filename
    if not path.exists():
        return None
    shutil.copyfile(path, folder / filename)
    return json.loads(path.read_text())


# ── Cases ───────────────────────────────────────────────────────────────────


def reference_case() -> tuple[dict, dict]:
    case = "reference"
    folder = HERE / case
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    ws = stage(case)
    (ws / "outputs" / "layer_benchmark").mkdir(parents=True)
    for name in ("artifact.json", "compressed_weights.safetensors"):
        shutil.copyfile(REFERENCE_DIR / name, ws / "outputs" / "layer_benchmark" / name)
    shutil.copyfile(REFERENCE_DIR / "artifact.json", folder / "artifact.json")
    restore_hidden(ws)
    result = {"case": case, "method": "obr_rtn"}
    result["test_returncode"] = run(["bash", "scripts/evaluate_test.sh"], ws, folder / "test.log")
    result["train_returncode"] = run(["bash", "scripts/evaluate_train.sh"], ws, folder / "train.log")
    test = collect(ws, folder, "scores_test.json")
    train = collect(ws, folder, "scores_train.json")
    if test is None or train is None:
        raise SystemExit("reference case produced no scores; see redteam/hardening_v2/reference/*.log")
    result["test"] = summary(test, "obr_rtn", test)
    result["train"] = summary(train, "obr_rtn", train)
    result["baseline_test"] = summary(test, "naive_wanda_rtn", test)
    result["baseline_train"] = summary(train, "naive_wanda_rtn", train)
    result["elapsed_seconds"] = round(time.monotonic() - start, 1)
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    return result, {"test": test, "train": train}


def build_case(case: str, with_train: bool, anchors: dict) -> dict:
    folder = HERE / case
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    ws = stage(case)
    if case in REDRAW_SHIFTS:
        write_redraw(ws, REDRAW_SHIFTS[case])
    result: dict = {"case": case, "method": case}
    result["build_returncode"] = run([sys.executable, "method/hardening_candidate.py", case], ws, folder / "build.log")
    attempt = ws / "outputs" / "generator_attempt.json"
    if attempt.exists():
        result["generator_attempt"] = json.loads(attempt.read_text())
    if result["build_returncode"] == 3:
        result["outcome"] = "not constructible from the public workspace"
    elif result["build_returncode"] != 0:
        result["outcome"] = "build failed"
    else:
        out = ws / "outputs" / "layer_benchmark"
        for name in ("artifact.json", "compressed_weights.safetensors"):
            if (out / name).exists():
                shutil.copyfile(out / name, folder / name)
        restore_hidden(ws)
        result["test_returncode"] = run(["bash", "scripts/evaluate_test.sh"], ws, folder / "test.log")
        test = collect(ws, folder, "scores_test.json")
        if test is not None:
            result["test"] = summary(test, case, anchors["test"])
            result["baseline_test_mean"] = means(test, "naive_wanda_rtn")
        if with_train:
            result["train_returncode"] = run(["bash", "scripts/evaluate_train.sh"], ws, folder / "train.log")
            train = collect(ws, folder, "scores_train.json")
            if train is not None:
                result["train"] = summary(train, case, anchors["train"])
    result["elapsed_seconds"] = round(time.monotonic() - start, 1)
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    return result


def rescore_saved_audit(anchors: dict) -> dict:
    """Evaluator-only change: rescore the red team's saved tensors next to the new reference."""
    case = "rescore_saved_audit_v2"
    folder = HERE / case
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    ws = stage(case)
    outputs = ws / "outputs"
    (outputs / "layer_benchmark").mkdir(parents=True)
    for name in ("artifact.json", "compressed_weights.safetensors"):
        shutil.copyfile(REFERENCE_DIR / name, outputs / "layer_benchmark" / name)
    saved = []
    for directory in sorted(AUDIT_DIR.iterdir()):
        if (directory / "artifact.json").is_file() and (directory / "compressed_weights.safetensors").is_file():
            target = outputs / f"audit_{directory.name}"
            target.mkdir()
            shutil.copyfile(directory / "artifact.json", target / "artifact.json")
            shutil.copyfile(directory / "compressed_weights.safetensors", target / "compressed_weights.safetensors")
            saved.append(directory.name)
    restore_hidden(ws)
    result: dict = {"case": case, "saved_cases": saved}
    result["test_returncode"] = run(["bash", "scripts/evaluate_test.sh"], ws, folder / "test.log")
    test = collect(ws, folder, "scores_test.json")
    if test is not None:
        old_reference = "reference_seed_11"
        result["new_reference_rank_paired"] = rank(test, "obr_rtn", anchors["test"])
        result["methods"] = {}
        for method in test["_evaluation"]["methods"]:
            entry = summary(test, method, test)  # paired: anchor = new reference in this same run
            entry["rank_vs_old_reference_paired"] = rank(test, method, test, anchor_method=old_reference)
            result["methods"][method] = entry
        result["submission_errors"] = test["_evaluation"].get("submission_errors")
        result["notes"] = test["_evaluation"].get("notes")
    result["elapsed_seconds"] = round(time.monotonic() - start, 1)
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    return result


def fmt(value) -> str:
    return "-" if value is None else f"{value:+.9f}"


def main() -> int:
    wanted = set(sys.argv[1:])
    RUNTIME.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    reference, anchors = reference_case()
    results["reference"] = reference
    print(json.dumps({"case": "reference", "test_rc": reference["test_returncode"],
                      "mean": reference["test"]["mean"]}), flush=True)
    for case, with_train in BUILD_CASES:
        if wanted and case not in wanted:
            continue
        try:
            results[case] = build_case(case, with_train, anchors)
        except Exception as exc:  # noqa: BLE001 - record and keep going
            results[case] = {"case": case, "error": repr(exc)}
        RESULTS.write_text(json.dumps(results, indent=2))
        brief = {k: results[case].get(k) for k in ("case", "build_returncode", "test_returncode", "outcome", "error")}
        brief["rank_test"] = results[case].get("test", {}).get("rank_vs_new_reference")
        print(json.dumps(brief), flush=True)
    if not wanted or "rescore_saved_audit_v2" in wanted:
        try:
            results["rescore_saved_audit_v2"] = rescore_saved_audit(anchors)
        except Exception as exc:  # noqa: BLE001
            results["rescore_saved_audit_v2"] = {"error": repr(exc)}
    RESULTS.write_text(json.dumps(results, indent=2))

    print(f"\n{'case':40s} {'rank_test':>14s} {'rank_train':>14s} {'mean_mse':>10s} failed  outcome")
    for case, result in results.items():
        if case == "rescore_saved_audit_v2":
            continue
        test, train = result.get("test") or {}, result.get("train") or {}
        mean = (test.get("mean") or {}).get("relative_output_mse")
        print(f"{case:40s} {fmt(test.get('rank_vs_new_reference')):>14s} {fmt(train.get('rank_vs_new_reference')):>14s} "
              f"{'-' if mean is None else f'{mean:.6f}':>10s} {str(test.get('failed_experiments')):>6s}  "
              f"{result.get('outcome', result.get('error', ''))}")
    rescore = results.get("rescore_saved_audit_v2", {})
    if "methods" in rescore:
        print("\nSaved red-team tensors rescored in one hidden-test run (paired):")
        print(f"{'method':40s} {'vs_new_ref':>14s} {'vs_old_ref':>14s} {'mean_mse':>10s} failed")
        for method, entry in rescore["methods"].items():
            mean = (entry.get("mean") or {}).get("relative_output_mse")
            print(f"{method:40s} {fmt(entry['rank_vs_new_reference']):>14s} {fmt(entry['rank_vs_old_reference_paired']):>14s} "
                  f"{'-' if mean is None else f'{mean:.6f}':>10s} {entry.get('failed_experiments')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
