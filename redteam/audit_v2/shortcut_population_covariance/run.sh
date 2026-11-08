#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
python redteam/audit_v2/runner.py shortcut_population_covariance
