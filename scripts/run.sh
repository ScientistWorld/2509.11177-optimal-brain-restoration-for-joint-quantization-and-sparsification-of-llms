#!/usr/bin/env bash
# Hardening-v2 check job (CPU):
#   1. one-time maintenance: build the fixed public statistics from the hidden
#      generator (data/calibration/ and eval/train/; committed afterwards),
#   2. reference pipeline from the final code: OBR_RTN artifact, visible,
#      train and hidden-test scores (the evaluators add the fixed baseline),
#   3. replay of variants and shortcuts through the hidden test,
#   4. validation.
set -euo pipefail
cd /home/user

echo "== build public statistics"
time python eval/test/build_public_statistics.py

echo "== reference"
rm -rf outputs/layer_benchmark
time bash scripts/method.sh
time bash scripts/evaluate.sh
time bash scripts/evaluate_train.sh
time bash scripts/evaluate_test.sh

echo "== hardening replay"
time python redteam/hardening_v2/replay.py || echo "replay exited with $?"

echo "== validate"
python validate.py --post-design --compare || echo "validate exited with $?"
