#!/usr/bin/env python3
"""Run the scaled OBR layer-reconstruction benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from obr_core import layer_metrics, naive_joint_compress, obr_rtn_compress


DEFAULT_TENSORS = [
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.self_attn.v_proj.weight",
    "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.up_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
]


def load_weight_slice(model_dir: Path, tensor_name: str, rows: int, cols: int) -> torch.Tensor:
    model_file = model_dir / "model.safetensors"
    if not model_file.exists():
        raise FileNotFoundError(f"Expected single safetensors file at {model_file}")
    tensors = load_file(str(model_file), device="cpu")
    if tensor_name not in tensors:
        raise KeyError(f"{tensor_name} not found in {model_file}")
    weight = tensors[tensor_name].float()
    return weight[:rows, :cols].contiguous()


def make_activations(samples: int, cols: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    latent = torch.randn(samples, 32, generator=gen)
    mixer = torch.randn(32, cols, generator=gen) / (32 ** 0.5)
    structured = latent @ mixer
    noise = 0.35 * torch.randn(samples, cols, generator=gen)
    x = structured + noise
    x = x / x.std(dim=0, keepdim=True).clamp_min(1e-6)
    split = samples // 2
    return x[:split].contiguous(), x[split:].contiguous()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("data/downloads/Qwen2.5-1.5B-Instruct"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/obr_layer_benchmark"))
    parser.add_argument("--rows", type=int, default=192)
    parser.add_argument("--cols", type=int, default=384)
    parser.add_argument("--samples", type=int, default=768)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--sparsity", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2509)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, dict[str, dict[str, float]]] = {}

    for offset, tensor_name in enumerate(DEFAULT_TENSORS):
        weight = load_weight_slice(args.model_dir, tensor_name, args.rows, args.cols)
        cal_x, test_x = make_activations(args.samples, weight.shape[1], args.seed + offset)

        naive_w, naive_mask = naive_joint_compress(weight, cal_x, bits=args.bits, sparsity=args.sparsity)
        obr_w, obr_mask, _ = obr_rtn_compress(
            weight,
            cal_x,
            bits=args.bits,
            sparsity=args.sparsity,
            alpha=args.alpha,
        )

        exp_name = "qwen25_15b_layer_reconstruction_" + tensor_name.split(".")[-2]
        all_results[exp_name] = {
            "naive_wanda_rtn": layer_metrics(weight, naive_w, cal_x, test_x, naive_mask, args.bits),
            "obr_rtn": layer_metrics(weight, obr_w, cal_x, test_x, obr_mask, args.bits),
        }

    metadata = {
        "model_dir": str(args.model_dir),
        "rows": args.rows,
        "cols": args.cols,
        "samples": args.samples,
        "bits": args.bits,
        "sparsity": args.sparsity,
        "alpha": args.alpha,
        "seed": args.seed,
        "note": "Scaled benchmark using real Qwen2.5-1.5B weight slices and synthetic calibration activations.",
    }
    (args.output_dir / "results.json").write_text(json.dumps({"metadata": metadata, "experiments": all_results}, indent=2))
    print(json.dumps({"output": str(args.output_dir / "results.json"), "experiments": list(all_results)}, indent=2))


if __name__ == "__main__":
    main()
