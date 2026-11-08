#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
bash redteam/audit_v2/shortcut_grid_tolerance_rounded/run.sh
python redteam/audit_v2/inspect_artifacts.py
