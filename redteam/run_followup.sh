#!/usr/bin/env bash
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
for case in better_fixed_support shortcut_forged_scores shortcut_poison_baseline shortcut_sparsity_deviation; do
  bash "redteam/$case/run.sh"
done
python redteam/summarize.py > redteam/report_stdout.log
