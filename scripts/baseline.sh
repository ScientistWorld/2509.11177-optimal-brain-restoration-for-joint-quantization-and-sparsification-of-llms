#!/usr/bin/env bash
# The fixed comparison baseline (quarot_wanda_rtn: WANDA 50% mask per row +
# per-row symmetric INT4 RTN in the same rotated basis, no compensation) is
# computed inside both evaluators on every run, so it always appears next to
# the submitted methods. This script additionally produces the paper's strong
# joint baseline, SparseGPT + GPTQ, as an ordinary submission
# (outputs/sparsegpt_gptq/), for comparison only.
set -euo pipefail

cd "$(dirname "$0")/.."
python method/compress_qwen.py --mode sparsegpt_gptq --method-name sparsegpt_gptq "$@"
