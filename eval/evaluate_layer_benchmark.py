#!/usr/bin/env python3
"""Evaluate OBR benchmark artifacts and write scoring/scores.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("outputs/obr_layer_benchmark/results.json"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    artifact = json.loads(args.artifacts.read_text())
    scores = {"experiments": {}}
    for exp_name, methods in artifact["experiments"].items():
        scores["experiments"][exp_name] = {"results": methods}

    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
