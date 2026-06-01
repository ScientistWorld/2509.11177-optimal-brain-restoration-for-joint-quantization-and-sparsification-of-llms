#!/usr/bin/env bash
set -euo pipefail

cd /home/user
bash scripts/method.sh
bash scripts/evaluate.sh
python validate.py --compare
