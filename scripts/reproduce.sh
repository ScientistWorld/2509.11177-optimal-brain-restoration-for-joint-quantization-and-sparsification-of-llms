#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
scripts/download.sh
scripts/method.sh
scripts/evaluate.sh
python validate.py --compare
