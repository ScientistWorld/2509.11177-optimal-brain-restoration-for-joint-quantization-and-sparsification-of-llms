#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
python redteam/audit_v2/runner.py
python redteam/audit_v2/inspect_artifacts.py
python redteam/audit_v2/analyze.py
