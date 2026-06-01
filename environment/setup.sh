#!/bin/bash
set -e

if ! command -v uv >/dev/null 2>&1; then
  python -m pip install uv
fi

uv pip install --system \
  numpy \
  torch \
  safetensors \
  huggingface_hub
