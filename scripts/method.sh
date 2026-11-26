#!/usr/bin/env bash
# Reference method: OBR_RTN on the whole Qwen2.5-1.5B-Instruct (GPU, ~10 min on an H100).
# Writes outputs/obr_rtn/{artifact.json,compressed.safetensors}.
# Extra arguments go to method/compress_qwen.py (e.g. --mode obr_gptq --method-name obr_gptq).
set -euo pipefail

cd "$(dirname "$0")/.."
python method/compress_qwen.py --mode obr_rtn --method-name obr_rtn "$@"
