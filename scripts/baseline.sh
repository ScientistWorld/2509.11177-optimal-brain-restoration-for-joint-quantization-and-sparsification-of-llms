#!/usr/bin/env bash
# The comparison baseline (WANDA 50% mask + per-row symmetric 4-bit RTN, no
# compensation) is computed inside the evaluators on every run, so it is
# always present in scoring/scores*.json next to the submitted methods.
# This script produces the reference method's artifact and scores both.
set -euo pipefail

cd "$(dirname "$0")/.."
python method/run_layer_benchmark.py "$@"
scripts/evaluate.sh
