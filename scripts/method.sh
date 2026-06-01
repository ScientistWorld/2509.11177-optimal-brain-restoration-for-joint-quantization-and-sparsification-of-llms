#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python method/run_layer_benchmark.py "$@"
