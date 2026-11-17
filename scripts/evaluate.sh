#!/usr/bin/env bash
# Development scoring on the visible split (WikiText-2 validation perplexity,
# train-split zero-shot items); writes scoring/scores.json. Scores every
# method under outputs/*/artifact.json plus the evaluator's fixed baseline.
# Needs a GPU.
set -euo pipefail

cd "$(dirname "$0")/.."
python eval/train/evaluate.py --scores scoring/scores.json
