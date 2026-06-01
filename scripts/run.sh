#!/usr/bin/env bash
set -euo pipefail

cd /home/user
scripts/method.sh
scripts/evaluate.sh
python validate.py --compare
