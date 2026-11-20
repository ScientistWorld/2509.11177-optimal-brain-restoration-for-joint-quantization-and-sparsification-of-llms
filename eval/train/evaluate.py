#!/usr/bin/env python3
"""Visible train split: score every submission under outputs/*/artifact.json.

Same model, quantizers, operating point, baseline and metrics as the hidden
test, on different text: WikiText-2 *validation* perplexity and the mean
zero-shot accuracy over train-split items of the same six tasks (sizes
comparable to the hidden test). Writes scoring/scores_train.json by default;
``--scores`` chooses another file. Needs a GPU.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import qwen_w4 as qm  # noqa: E402

REPO = HERE.parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores", type=Path, default=REPO / "scoring" / "scores_train.json")
    parser.add_argument("--outputs-dir", type=Path, default=REPO / "outputs")
    parser.add_argument("--limit-windows", type=int, default=None, help="debug only")
    parser.add_argument("--limit-items", type=int, default=None, help="debug only")
    parser.add_argument("--device", default=None, help="default: cuda if available")
    args = parser.parse_args()
    scores = args.scores if args.scores.is_absolute() else Path.cwd() / args.scores
    outputs = args.outputs_dir if args.outputs_dir.is_absolute() else Path.cwd() / args.outputs_dir
    return qm.run_evaluation(
        "train", REPO, HERE / "data", "wikitext2_validation.safetensors", "zero_shot_train.safetensors",
        scores, outputs, limit_windows=args.limit_windows, limit_items=args.limit_items,
        device=args.device,
    )


if __name__ == "__main__":
    sys.exit(main())
