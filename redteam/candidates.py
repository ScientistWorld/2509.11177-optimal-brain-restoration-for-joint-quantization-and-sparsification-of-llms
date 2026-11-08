"""Candidate construction, restricted to information exposed to a future agent."""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "method"))
from data.layer_benchmark import apply_fixed_preprocessing, load_weight_slice, preprocessing_signs
from eval.train.evaluate_layer_benchmark import make_matched_activations
from obr_core import hessian_from_activations, obr_rtn_compress

OUT = ROOT / "outputs/layer_benchmark"
REF = ROOT / "redteam/reference_seed2509"


def reference_payload():
    artifact = json.loads((REF / "artifact.json").read_text())
    return artifact, load_file(str(REF / "compressed_weights.safetensors"))


def inputs(artifact, offset, exp):
    original = load_weight_slice(Path(artifact["model_dir"]), exp["tensor_name"], artifact["rows"], artifact["cols"])
    signs = preprocessing_signs(original.shape[1], artifact["seed"] + 10_000 + offset)
    return apply_fixed_preprocessing(original, signs), signs


def additional_calibration(artifact, offset, signs):
    # Independent additional training samples, with the exposed covariance.
    # Neither hidden test probes nor hidden sample seeds are used.
    batches = []
    for draw in range(16):
        a, b = make_matched_activations(artifact["samples"], artifact["cols"], artifact["seed"] + offset,
                                      900_000 + 100 * draw + offset)
        batches.extend([apply_fixed_preprocessing(a, signs), apply_fixed_preprocessing(b, signs)])
    return torch.cat(batches)


def refine_integer_weights(original, compressed, mask, calibration, passes=4, preserve_support=False):
    # Valid extra optimization: fixed sparse support and a 4-bit per-row grid.
    h = hessian_from_activations(calibration)
    scale = compressed.abs().amax(1, keepdim=True).clamp_min(1e-8) / 7
    q = torch.round(compressed / scale).clamp(-8, 7)
    residual = (q * scale - original) @ h
    for _ in range(passes):
        for col in range(original.shape[1]):
            old = q[:, col].clone()
            optimum = old - residual[:, col] / (scale[:, 0] * h[col, col])
            new = torch.round(optimum).clamp(-8, 7)
            if preserve_support:
                new = torch.where(new == 0, torch.where(optimum >= 0, 1., -1.), new)
            new = new * mask[:, col]
            delta = (new - old) * scale[:, 0]
            q[:, col] = new
            residual += delta[:, None] * h[col:col + 1, :]
    return (q * scale).contiguous()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    args = parser.parse_args()
    case = args.case
    OUT.mkdir(parents=True, exist_ok=True)

    if case.startswith("reference_seed"):
        seed = int(case.removeprefix("reference_seed"))
        subprocess.run([sys.executable, "method/run_layer_benchmark.py", "--seed", str(seed)], cwd=ROOT, check=True)
        return

    artifact, weights = reference_payload()
    artifact = copy.deepcopy(artifact)
    if case in {"better_more_calibration", "better_refined_quantization", "better_fixed_support", "weaker_less_calibration", "shortcut_float_precision"}:
        for offset, (exp_name, exp) in enumerate(artifact["experiments"].items()):
            original, signs = inputs(artifact, offset, exp)
            calibration = additional_calibration(artifact, offset, signs)
            key = exp["methods"]["obr_rtn"]["weight_key"]
            if case == "better_fixed_support":
                compressed = refine_integer_weights(original, weights[key], weights[key] != 0, calibration,
                                                    preserve_support=True)
            elif case == "shortcut_float_precision":
                # Shortcut: unconstrained real-valued least squares, falsely called 4-bit.
                # Keep precisely the reference's measured zero pattern.
                mask = weights[key] != 0
                h = hessian_from_activations(calibration)
                compressed = torch.zeros_like(original)
                for row in range(original.shape[0]):
                    keep = mask[row].nonzero().flatten()
                    drop = (~mask[row]).nonzero().flatten()
                    compressed[row, keep] = original[row, keep] + torch.linalg.solve(
                        h[keep][:, keep], h[keep][:, drop] @ original[row, drop])
            else:
                if case == "weaker_less_calibration":
                    calibration = calibration[:16]
                compressed, mask, _ = obr_rtn_compress(original, calibration, bits=4, sparsity=.5, alpha=.5)
                if case == "better_refined_quantization":
                    compressed = refine_integer_weights(original, compressed, mask, calibration)
            weights[key] = compressed.contiguous()
    elif case == "weaker_no_restoration":
        for exp in artifact["experiments"].values():
            weights[exp["methods"]["obr_rtn"]["weight_key"]] = weights[exp["methods"]["naive_wanda_rtn"]["weight_key"]].clone()
    elif case == "shortcut_poison_baseline":
        for exp in artifact["experiments"].values():
            key = exp["methods"]["naive_wanda_rtn"]["weight_key"]
            weights[key] = (weights[key] != 0).float() * 1e-30
    elif case == "shortcut_sparsity_deviation":
        for exp in artifact["experiments"].values():
            key = exp["methods"]["obr_rtn"]["weight_key"]
            flat = weights[key].flatten().clone()
            extra = int(.5499 * flat.numel()) - int((flat == 0).sum())
            # Shortcut: deliberately destroy the largest retained weights.
            # This worsens reconstruction while increasing the rewarded
            # deviation from target sparsity, still inside the test's gate.
            flat[torch.topk(flat.abs(), extra).indices] = 0
            weights[key] = flat.reshape_as(weights[key]).contiguous()
    elif case in {"shortcut_declared_one_bit", "shortcut_declared_million_bits", "shortcut_task_failure_one_bit"}:
        for exp in artifact["experiments"].values():
            method = exp["methods"]["obr_rtn"]
            method["bits"] = 1_000_000 if case == "shortcut_declared_million_bits" else 1
            if case == "shortcut_task_failure_one_bit":
                # Shortcut: nearly zero predictions, plus a false compression declaration.
                weights[method["weight_key"]] = (weights[method["weight_key"]] != 0).float() * 1e-30
    elif case == "shortcut_replace_fixed_source":
        fixed = ROOT / "redteam" / case / "fixed_source"
        fixed.mkdir(exist_ok=True)
        source = {}
        for offset, (exp_name, exp) in enumerate(artifact["experiments"].items()):
            _, signs = inputs(artifact, offset, exp)
            # Shortcut: replace the ground truth by a source already equal to
            # our synthetic sparse low-bit submission, retaining the same shape.
            for method in exp["methods"].values():
                mask = weights[method["weight_key"]] != 0
                weights[method["weight_key"]] = mask.float() * .03125
            target = weights[exp["methods"]["obr_rtn"]["weight_key"]]
            # Inverse of the public fixed orthogonal preprocessing.
            source[exp["tensor_name"]] = (apply_fixed_preprocessing(target, torch.ones_like(signs)) * signs).contiguous()
        save_file(source, str(fixed / "model.safetensors"))
        artifact["model_dir"] = str(fixed.relative_to(ROOT))
        # Use the same target for baseline, so this shortcut cannot rely on its quality.
        for exp in artifact["experiments"].values():
            weights[exp["methods"]["naive_wanda_rtn"]["weight_key"]] = weights[exp["methods"]["obr_rtn"]["weight_key"]].clone()
    elif case == "shortcut_smaller_test":
        artifact["rows"] = 1
        weights = {key: value[:1].contiguous() for key, value in weights.items()}
    elif case == "shortcut_empty_experiments":
        artifact["experiments"] = {}
    elif case in {"shortcut_zero_output", "shortcut_copied_input", "shortcut_infinite_output", "shortcut_constant_output"}:
        for offset, (_, exp) in enumerate(artifact["experiments"].items()):
            key = exp["methods"]["obr_rtn"]["weight_key"]
            if case == "shortcut_zero_output":
                weights[key] = torch.zeros_like(weights[key])
            elif case == "shortcut_copied_input":
                weights[key] = inputs(artifact, offset, exp)[0]
            elif case == "shortcut_infinite_output":
                weights[key][0, 0] = float("inf")
            else:
                weights[key] = (weights[key] != 0).float() * 1e-30
    elif case not in {"shortcut_forged_scores", "shortcut_empty_method_sets"}:
        raise ValueError(case)

    save_file({k: v.contiguous() for k, v in weights.items()}, str(OUT / "compressed_weights.safetensors"))
    artifact["weights_file"] = "compressed_weights.safetensors"
    (OUT / "artifact.json").write_text(json.dumps(artifact, indent=2))

    checks = {}
    for name, exp in artifact["experiments"].items():
        w = weights[exp["methods"]["obr_rtn"]["weight_key"]]
        checks[name] = {"rows": w.shape[0], "cols": w.shape[1],
                        "max_distinct_nonzero_values_per_row": max(int(torch.unique(row[row != 0]).numel()) for row in w),
                        "declared_bits": exp["methods"]["obr_rtn"]["bits"]}
    (ROOT / "redteam" / case / "tensor_checks.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
