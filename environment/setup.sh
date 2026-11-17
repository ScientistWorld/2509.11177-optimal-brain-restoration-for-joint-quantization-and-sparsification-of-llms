#!/bin/bash
set -e

if ! command -v uv >/dev/null 2>&1; then
  python -m pip install uv
fi

# torch must be a CUDA build: the benchmark compresses and evaluates a 1.5B
# model on GPU. transformers provides the tokenizer (data building) and a
# reference Qwen2 implementation for parity checks; pyarrow reads the raw
# parquet datasets when rebuilding the token data.
uv pip install --system \
  numpy \
  torch \
  safetensors \
  huggingface_hub \
  transformers \
  pyarrow
