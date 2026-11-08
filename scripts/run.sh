#!/usr/bin/env bash
# Reference pipeline end to end: OBR_RTN artifact, visible scores, train and
# hidden-test scores (the evaluators add the fixed baseline), validation.
#
# Maintenance and audit steps that are not part of the reference run:
#   python eval/test/build_public_statistics.py   # rebuild the committed
#       calibration / train-probe statistics from the hidden generator
#   python redteam/hardening_v2/replay.py         # variants and shortcuts
#       through the hidden test (see HARDENING.md)
set -euo pipefail
cd /home/user

rm -rf outputs/layer_benchmark
bash scripts/method.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --post-design --compare
