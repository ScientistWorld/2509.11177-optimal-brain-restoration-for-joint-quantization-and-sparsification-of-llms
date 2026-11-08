#!/usr/bin/env python3
"""Run OBR_RTN on the compressed-layer benchmark and write a tensor artifact.

The artifact lists, per experiment, the safetensors key holding the method's
compressed (dequantized, float32) weight. The evaluator recomputes every
metric from those tensors; the comparison baseline is computed by the
evaluator itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.layer_benchmark import CALIBRATION_SAMPLES, DEFAULT_TENSORS, MODEL_DIR, benchmark_layer
from obr_core import obr_rtn_compress


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/layer_benchmark"))
    parser.add_argument("--method-name", default="obr_rtn")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--sparsity", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--prune-n", type=int, default=0, help="N in N:M pruning; 0 uses unstructured pruning")
    parser.add_argument("--prune-m", type=int, default=0, help="M in N:M pruning; 0 uses unstructured pruning")
    parser.add_argument("--calibration-samples", type=int, default=CALIBRATION_SAMPLES)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    experiments = {}
    for index, _ in enumerate(DEFAULT_TENSORS):
        layer = benchmark_layer(index, model_dir=args.model_dir, calibration_samples=args.calibration_samples)
        compressed, _, _ = obr_rtn_compress(
            layer.weight,
            layer.calibration,
            bits=args.bits,
            sparsity=args.sparsity,
            alpha=args.alpha,
            prune_n=args.prune_n,
            prune_m=args.prune_m,
        )
        key = f"{layer.experiment}.{args.method_name}.weight"
        tensors[key] = compressed.float().contiguous()
        experiments[layer.experiment] = {
            "tensor_name": layer.tensor_name,
            "methods": {args.method_name: {"weight_key": key}},
        }
        print(f"{layer.experiment}: wrote {key}", flush=True)

    weights_path = args.output_dir / "compressed_weights.safetensors"
    save_file(tensors, str(weights_path))
    artifact = {
        "format": "compressed_layer_benchmark/v2",
        "weights_file": weights_path.name,
        "experiments": experiments,
        "method_config": {
            "method": args.method_name,
            "bits": args.bits,
            "sparsity": args.sparsity,
            "alpha": args.alpha,
            "prune_n": args.prune_n,
            "prune_m": args.prune_m,
            "calibration_samples": args.calibration_samples,
        },
        "note": "Informational config only. The evaluator ignores every field except weights_file and the weight_key entries.",
    }
    (args.output_dir / "artifact.json").write_text(json.dumps(artifact, indent=2))
    print(json.dumps({"output": str(args.output_dir / "artifact.json"), "experiments": list(experiments)}, indent=2))


if __name__ == "__main__":
    main()
