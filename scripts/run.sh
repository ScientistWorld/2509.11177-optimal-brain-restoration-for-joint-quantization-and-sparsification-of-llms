#!/usr/bin/env bash
# Reference pipeline end to end (GPU, ~30 min on an H100): OBR_RTN artifact,
# train and hidden-test scores (the evaluators add the fixed baseline), validation.
#
# Maintenance and audit steps that are not part of the reference run:
#   bash eval/test/fetch_raw_text.sh <dir> && \
#     python eval/test/build_text_data.py --raw-dir <dir>   # rebuild committed token data
#   bash redteam/hardening_v3/run_cases.sh                  # variants, shortcuts, robustness (HARDENING.md)
set -euo pipefail
cd /home/user

rm -rf outputs/obr_rtn
bash scripts/method.sh
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json   # same as scripts/evaluate.sh
bash scripts/evaluate_test.sh
python validate.py --post-design --compare
