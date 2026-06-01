#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [ ! -e outputs/obr_layer_benchmark/artifact.json ] && [ -e outputs/obr_layer_benchmark/results.json ]; then
  echo "Found legacy results.json but no tensor artifact. Re-run scripts/method.sh so evaluation can recompute metrics." >&2
  exit 2
fi
python eval/test/evaluate_layer_benchmark.py --scores scoring/scores_test.json --train-scores scoring/scores_train.json "$@"
