#!/usr/bin/env bash
# Visible train split: same scoring as the hidden test on independent probes.
set -euo pipefail

cd "$(dirname "$0")/.."
python eval/train/evaluate_layer_benchmark.py --scores scoring/scores_train.json
