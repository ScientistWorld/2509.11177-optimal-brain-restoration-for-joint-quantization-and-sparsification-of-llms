#!/usr/bin/env bash
# Hardening check job: reference pipeline from the final code, then the
# replay of variants and fixed shortcuts through the hidden test.
set -uo pipefail
cd /home/user

rm -rf outputs/layer_benchmark outputs/obr_layer_benchmark
set -e
echo "== method"; time bash scripts/method.sh
echo "== evaluate (scores.json)"; time bash scripts/evaluate.sh
echo "== evaluate_train"; time bash scripts/evaluate_train.sh
echo "== evaluate_test"; time bash scripts/evaluate_test.sh
set +e
echo "== hardening replay"; time python redteam/hardening_replay/replay.py
echo "== validate"; python validate.py --post-design --compare
exit 0
