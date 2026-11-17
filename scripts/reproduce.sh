#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
scripts/download.sh
scripts/method.sh
scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json   # same as scripts/evaluate.sh
scripts/evaluate_test.sh
python validate.py --post-design --compare
