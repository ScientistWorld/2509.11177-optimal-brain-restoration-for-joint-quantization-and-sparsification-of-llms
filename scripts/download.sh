#!/usr/bin/env bash
# Estimated download: ~3.1 GB. Disk usage after download: ~3.1 GB.
# Fetches the pinned Qwen2.5-1.5B-Instruct checkpoint whose layer-0 slices the
# evaluators verify by SHA-256.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/downloads

MODEL_DIR=data/downloads/Qwen2.5-1.5B-Instruct
REVISION=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
if [ ! -s "$MODEL_DIR/model.safetensors" ]; then
  python - "$MODEL_DIR" "$REVISION" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen2.5-1.5B-Instruct",
    revision=sys.argv[2],
    local_dir=sys.argv[1],
    allow_patterns=["model.safetensors", "config.json", "LICENSE", "README.md"],
)
PY
fi
