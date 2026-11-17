#!/usr/bin/env bash
# Visible train split: same scoring as the hidden test on different text.
# Writes scoring/scores_train.json. Needs a GPU.
set -euo pipefail

cd "$(dirname "$0")/.."
python eval/train/evaluate.py
