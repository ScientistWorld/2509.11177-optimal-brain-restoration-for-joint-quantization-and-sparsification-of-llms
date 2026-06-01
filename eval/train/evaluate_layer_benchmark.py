#!/usr/bin/env python3
"""Score the visible train slice for the compressed layer benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.layer_benchmark import apply_fixed_preprocessing, load_weight_slice, preprocessing_signs


SLICE = "train"
SAMPLE_SEED_OFFSET = 20_000


def make_matched_activations(samples: int, cols: int, mixer_seed: int, sample_seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw fresh probes with the same synthetic covariance used to build artifacts."""
    mixer_gen = torch.Generator(device="cpu").manual_seed(mixer_seed)
    # Preserve the original data generator's draw order so the mixer matches the
    # method artifact distribution while samples remain independent per slice.
    _ = torch.randn(samples, 32, generator=mixer_gen)
    mixer = torch.randn(32, cols, generator=mixer_gen) / (32**0.5)

    sample_gen = torch.Generator(device="cpu").manual_seed(sample_seed)
    latent = torch.randn(samples, 32, generator=sample_gen)
    structured = latent @ mixer
    noise = 0.35 * torch.randn(samples, cols, generator=sample_gen)
    x = structured + noise
    x = x / x.std(dim=0, keepdim=True).clamp_min(1e-6)
    split = samples // 2
    return x[:split].contiguous(), x[split:].contiguous()


def hessian_from_activations(calibration_x: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    x = calibration_x.float()
    hessian = 2.0 * (x.T @ x) / max(1, x.shape[0])
    diag_mean = torch.diag(hessian).mean().clamp_min(1e-8)
    return hessian + damp * diag_mean * torch.eye(hessian.shape[0], dtype=hessian.dtype)


def layer_metrics(
    original: torch.Tensor,
    compressed: torch.Tensor,
    calibration_x: torch.Tensor,
    probe_x: torch.Tensor,
    bits: int,
) -> dict[str, float]:
    if original.shape != compressed.shape:
        raise ValueError(f"Compressed tensor shape {tuple(compressed.shape)} != original {tuple(original.shape)}")
    if not torch.isfinite(compressed).all():
        raise ValueError("Compressed tensor contains non-finite values")

    original = original.float()
    compressed = compressed.float()
    probe_x = probe_x.float()
    diff = compressed - original
    y = probe_x @ original.T
    y_diff = probe_x @ diff.T
    denom = torch.mean(y.pow(2)).clamp_min(1e-12)
    rel_mse = torch.mean(y_diff.pow(2)) / denom
    row_denom = torch.mean(y.pow(2), dim=0).clamp_min(1e-12)
    row_rel_mse = torch.mean(y_diff.pow(2), dim=0) / row_denom
    rel_mse_p95 = torch.quantile(row_rel_mse, 0.95)
    hessian = hessian_from_activations(calibration_x)
    h_loss = torch.einsum("oi,ij,oj->", diff, hessian, diff) / original.shape[0]
    sparsity = (compressed == 0).float().mean()
    sparsity_pct = float(sparsity.item() * 100.0)
    if not 45.0 <= float(sparsity.item() * 100.0) <= 55.0:
        raise ValueError(f"Expected about 50% sparsity, got {float(sparsity.item() * 100.0):.2f}%")
    return {
        "relative_output_mse": float(rel_mse.item()),
        "relative_output_mse_p95": float(rel_mse_p95.item()),
        "hessian_objective": float(h_loss.item()),
        "sparsity_pct": sparsity_pct,
        "sparsity_error_pct": abs(sparsity_pct - 50.0),
        "weight_bits": float(bits),
        "weight_bits_error": abs(float(bits) - 4.0),
        "compression_factor": float(16.0 / (bits * (1.0 - sparsity.item()))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("outputs/layer_benchmark/artifact.json"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    artifact = json.loads(args.artifacts.read_text())
    weights = load_file(str(args.artifacts.parent / artifact["weights_file"]), device="cpu")
    scores = {
        "slice": SLICE,
        "experiments": {},
    }

    for offset, (exp_name, exp) in enumerate(artifact["experiments"].items()):
        original = load_weight_slice(Path(artifact["model_dir"]), exp["tensor_name"], artifact["rows"], artifact["cols"])
        mixer_seed = int(artifact["seed"]) + offset
        sample_seed = int(artifact["seed"]) + SAMPLE_SEED_OFFSET + offset
        cal_x, probe_x = make_matched_activations(artifact["samples"], original.shape[1], mixer_seed, sample_seed)
        if artifact.get("preprocessing", "none") == "fixed_orthogonal":
            signs = preprocessing_signs(original.shape[1], int(artifact["seed"]) + 10_000 + offset)
            original = apply_fixed_preprocessing(original, signs)
            cal_x = apply_fixed_preprocessing(cal_x, signs)
            probe_x = apply_fixed_preprocessing(probe_x, signs)

        scores["experiments"][exp_name] = {
            "slice": SLICE,
            "results": {},
        }
        for method_name, method in exp["methods"].items():
            key = method["weight_key"]
            if key not in weights:
                raise KeyError(f"Missing compressed tensor {key}")
            scores["experiments"][exp_name]["results"][method_name] = layer_metrics(
                original,
                weights[key],
                cal_x,
                probe_x,
                int(method["bits"]),
            )

    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
