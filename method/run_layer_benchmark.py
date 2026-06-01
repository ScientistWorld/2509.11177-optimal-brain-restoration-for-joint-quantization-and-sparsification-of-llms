#!/usr/bin/env python3
"""Run the scaled OBR layer-reconstruction benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.layer_benchmark import (
    DEFAULT_TENSORS,
    apply_fixed_preprocessing,
    experiment_name,
    load_weight_slice,
    make_activations,
    preprocessing_signs,
)
from obr_core import naive_joint_compress, obr_rtn_compress


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("data/downloads/Qwen2.5-1.5B-Instruct"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/layer_benchmark"))
    parser.add_argument("--rows", type=int, default=192)
    parser.add_argument("--cols", type=int, default=512)
    parser.add_argument("--samples", type=int, default=768)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--sparsity", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--prune-n", type=int, default=0, help="N in N:M pruning; 0 uses unstructured pruning")
    parser.add_argument("--prune-m", type=int, default=0, help="M in N:M pruning; 0 uses unstructured pruning")
    parser.add_argument("--preprocessing", choices=("fixed_orthogonal", "none"), default="fixed_orthogonal")
    parser.add_argument("--seed", type=int, default=2509)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tensor_artifacts = {}
    experiments = {}

    for offset, tensor_name in enumerate(DEFAULT_TENSORS):
        weight = load_weight_slice(args.model_dir, tensor_name, args.rows, args.cols)
        cal_x, test_x = make_activations(args.samples, weight.shape[1], args.seed + offset)
        if args.preprocessing == "fixed_orthogonal":
            signs = preprocessing_signs(weight.shape[1], args.seed + 10_000 + offset)
            weight = apply_fixed_preprocessing(weight, signs)
            cal_x = apply_fixed_preprocessing(cal_x, signs)
        del test_x

        naive_w, naive_mask = naive_joint_compress(
            weight,
            cal_x,
            bits=args.bits,
            sparsity=args.sparsity,
            prune_n=args.prune_n,
            prune_m=args.prune_m,
        )
        obr_w, obr_mask, _ = obr_rtn_compress(
            weight,
            cal_x,
            bits=args.bits,
            sparsity=args.sparsity,
            alpha=args.alpha,
            prune_n=args.prune_n,
            prune_m=args.prune_m,
        )

        exp_name = experiment_name(tensor_name)
        tensor_artifacts[f"{exp_name}.naive_wanda_rtn.weight"] = naive_w.cpu()
        tensor_artifacts[f"{exp_name}.obr_rtn.weight"] = obr_w.cpu()
        experiments[exp_name] = {
            "tensor_name": tensor_name,
            "methods": {
                "naive_wanda_rtn": {"weight_key": f"{exp_name}.naive_wanda_rtn.weight", "bits": args.bits},
                "obr_rtn": {"weight_key": f"{exp_name}.obr_rtn.weight", "bits": args.bits},
            },
        }

    weights_path = args.output_dir / "compressed_weights.safetensors"
    save_file(tensor_artifacts, str(weights_path))
    metadata = {
        "model_dir": str(args.model_dir),
        "weights_file": weights_path.name,
        "rows": args.rows,
        "cols": args.cols,
        "samples": args.samples,
        "bits": args.bits,
        "sparsity": args.sparsity,
        "alpha": args.alpha,
        "prune_n": args.prune_n,
        "prune_m": args.prune_m,
        "preprocessing": args.preprocessing,
        "seed": args.seed,
        "experiments": experiments,
        "note": "Scaled benchmark using real Qwen2.5-1.5B weight slices, fixed orthogonal preprocessing, and synthetic calibration activations. Metrics are recomputed by eval/ from compressed tensors.",
    }
    (args.output_dir / "artifact.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({"output": str(args.output_dir / "artifact.json"), "experiments": list(experiments)}, indent=2))


if __name__ == "__main__":
    main()
