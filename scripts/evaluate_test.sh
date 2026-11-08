#!/usr/bin/env bash
# Hidden test: scores every method found under outputs/*/artifact.json against
# the fixed baseline on held-out probes. Takes no arguments.
set -euo pipefail

cd "$(dirname "$0")/.."
python eval/test/evaluate_layer_benchmark.py
