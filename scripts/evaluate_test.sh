#!/usr/bin/env bash
# Hidden test: scores every method under outputs/*/artifact.json (plus the
# fixed baseline) by WikiText-2 test perplexity and zero-shot accuracy at
# W4A4KV4 with >= 50% zero weight codes. Takes no arguments; writes
# scoring/scores_test.json. Needs a GPU (~5 min per method on an A100).
set -euo pipefail

cd "$(dirname "$0")/.."
python eval/test/evaluate.py
