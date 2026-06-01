#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python eval/evaluate_layer_benchmark.py "$@"
