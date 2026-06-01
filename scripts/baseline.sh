#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
# Baseline scores are produced alongside OBR by the benchmark runner:
# naive WANDA pruning followed by RTN quantization at the same bit width
# and sparsity.
python method/run_layer_benchmark.py "$@"
scripts/evaluate.sh
