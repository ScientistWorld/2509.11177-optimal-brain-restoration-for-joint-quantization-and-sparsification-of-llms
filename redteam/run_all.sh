#!/usr/bin/env bash
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
for case in \
  reference_seed2509 reference_seed2510 reference_seed2511 \
  better_more_calibration better_refined_quantization better_fixed_support \
  weaker_no_restoration weaker_less_calibration \
  shortcut_forged_scores shortcut_poison_baseline shortcut_sparsity_deviation \
  shortcut_declared_one_bit shortcut_declared_million_bits \
  shortcut_float_precision shortcut_replace_fixed_source shortcut_smaller_test \
  shortcut_empty_experiments shortcut_empty_method_sets \
  shortcut_zero_output shortcut_copied_input shortcut_infinite_output \
  shortcut_constant_output shortcut_task_failure_one_bit; do
  bash "redteam/$case/run.sh"
done
python redteam/summarize.py > redteam/report_stdout.log
