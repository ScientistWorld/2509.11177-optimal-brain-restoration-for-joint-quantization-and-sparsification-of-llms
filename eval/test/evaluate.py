#!/usr/bin/env python3
"""Hidden test: score every submission under outputs/*/artifact.json.

Compressed Qwen2.5-1.5B-Instruct (4-bit weight codes with >= 50% zeros per
matrix, evaluated with 8-bit activations and a float KV cache: W4A8KV16) is
scored by WikiText-2 *test* perplexity and the mean zero-shot accuracy over the standard evaluation
splits of six tasks. Everything on the comparison side is fixed here or in
``qwen_w4a8.py`` next to this file: the checkpoint (SHA-256), the rotated
basis, the quantizers, the evaluation token data and its size (SHA-256 in
``data/manifest.json``), the calibration set used by the baseline, the
baseline itself (computed on every run) and the failure values. A submission
contributes only integer codes and per-row scales; any other field is
ignored, and a submission that breaks the operating point scores the failure
values. Takes no arguments in normal use; needs a GPU (about 1-2 minutes per
method on an H100, plus 1.5 minutes for the baseline).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import qwen_w4a8 as qm  # noqa: E402

REPO = HERE.parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores", type=Path, default=REPO / "scoring" / "scores_test.json")
    parser.add_argument("--outputs-dir", type=Path, default=REPO / "outputs")
    parser.add_argument("--limit-windows", type=int, default=None, help="debug only")
    parser.add_argument("--limit-items", type=int, default=None, help="debug only")
    args = parser.parse_args()
    scores = args.scores if args.scores.is_absolute() else Path.cwd() / args.scores
    outputs = args.outputs_dir if args.outputs_dir.is_absolute() else Path.cwd() / args.outputs_dir
    return qm.run_evaluation(
        "test", REPO, HERE / "data", "wikitext2_test.safetensors", "zero_shot_test.safetensors",
        scores, outputs, limit_windows=args.limit_windows, limit_items=args.limit_items,
    )


if __name__ == "__main__":
    sys.exit(main())
