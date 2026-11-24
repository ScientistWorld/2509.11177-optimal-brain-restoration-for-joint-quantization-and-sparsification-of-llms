#!/usr/bin/env python3
"""Numerical robustness of the evaluator, and float-model reference points.

1. The reference submission is scored on the hidden test with two different
   batchings (perplexity windows per batch, zero-shot token budget), under TF32
   and under full float32 matmuls. Changing the batch shapes changes GEMM
   accumulation order, as a different GPU model does.
2. The uncompressed (float-weight) model is scored on both splits in both
   scored settings: the upper reference for the benchmark's headroom.

Writes robustness.json next to this file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "eval" / "test"))
import qwen_w4 as qm  # noqa: E402


def scores(model, layers, ppl_ids, zs, batch_windows, budget):
    out = {}
    for exp, bits in qm.SETTINGS.items():
        ppl = qm.perplexity(model, layers, ppl_ids, quant=True, batch_windows=batch_windows, **bits)
        acc = zs.accuracy(model, layers, quant=True, token_budget=budget, **bits)
        out[exp] = {"ppl": ppl, "avg_acc": sum(acc.values()) / len(acc), "by_task": acc}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = torch.device(args.device) if args.device else qm.default_device()
    model = qm.build_rotated_model(REPO / "data" / "downloads" / qm.MODEL_DIRNAME, device)
    data = {
        "test": (REPO / "eval/test/data/wikitext2_test.safetensors", REPO / "eval/test/data/zero_shot_test.safetensors"),
        "train": (REPO / "eval/train/data/wikitext2_validation.safetensors",
                  REPO / "eval/train/data/zero_shot_train.safetensors"),
    }
    loaded = {s: (qm.load_tensor_file(p)[0]["input_ids"], qm.ZeroShotSet(z)) for s, (p, z) in data.items()}
    ref_layers, _, failure = qm.load_submission(REPO / "outputs/obr_rtn/compressed.safetensors", model)
    assert failure is None, failure
    out = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", "reference_test": {}}
    ppl_ids, zs = loaded["test"]
    for precision, tf32 in (("tf32", True), ("fp32", False)):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        for batch_windows, budget in ((4, 24576), (2, 16384)):
            t0 = time.time()
            key = f"{precision}_windows{batch_windows}_budget{budget}"
            out["reference_test"][key] = scores(model, ref_layers, ppl_ids, zs, batch_windows, budget)
            print(key, {e: (round(v["ppl"], 4), round(v["avg_acc"], 3)) for e, v in out["reference_test"][key].items()},
                  f"({time.time() - t0:.0f}s)", flush=True)
    del ref_layers
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out["float_weights"] = {}
    for split, (ppl_ids, zs) in loaded.items():
        out["float_weights"][split] = scores(model, model.layers, ppl_ids, zs, 4, 24576)
        print("float weights", split, {e: (round(v["ppl"], 4), round(v["avg_acc"], 3))
                                       for e, v in out["float_weights"][split].items()}, flush=True)
    (Path(__file__).parent / "robustness.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
