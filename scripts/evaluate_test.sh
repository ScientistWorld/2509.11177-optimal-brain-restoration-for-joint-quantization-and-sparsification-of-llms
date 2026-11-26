#!/usr/bin/env bash
# Hidden test: scores every method under outputs/*/artifact.json (plus the
# fixed baseline) by WikiText-2 test perplexity and zero-shot accuracy at
# W4A8KV16 with >= 50% zero weight codes. Takes no arguments; writes
# scoring/scores_test.json. Needs a GPU (~6 min per method on an H100, plus the baseline).
set -euo pipefail

cd "$(dirname "$0")/.."
python eval/test/evaluate.py
