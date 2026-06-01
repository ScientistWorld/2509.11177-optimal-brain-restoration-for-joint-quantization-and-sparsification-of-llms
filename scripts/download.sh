#!/usr/bin/env bash
# Estimated download: ~3.1 GB. Disk usage after download: ~3.1 GB.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/downloads

if [ ! -e data/downloads/Qwen2.5-1.5B-Instruct ]; then
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct \
    --local-dir-use-symlinks False
fi
