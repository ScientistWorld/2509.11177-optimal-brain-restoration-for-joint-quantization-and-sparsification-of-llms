#!/usr/bin/env bash
# Development scoring: runs the visible train evaluator and writes
# scoring/scores.json. Scores every method under outputs/*/artifact.json plus
# the fixed baseline computed inside eval/.
set -euo pipefail

cd "$(dirname "$0")/.."
python eval/train/evaluate_layer_benchmark.py --scores scoring/scores.json
