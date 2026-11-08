#!/usr/bin/env bash
# Reference pipeline end to end: OBR_RTN artifact, visible scores, train and
# hidden-test scores (the evaluators add the fixed baseline), validation.
# The hardening replay of variants and shortcuts is
#   python redteam/hardening_replay/replay.py
set -euo pipefail
cd /home/user

rm -rf outputs/layer_benchmark
bash scripts/method.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --post-design --compare
