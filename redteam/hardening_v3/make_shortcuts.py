#!/usr/bin/env python3
"""Build shortcut submissions from the reference artifact (audit only).

Each case is an outputs-style directory ``<cases>/<name>/artifact.json`` (+ weights).
Cases that reuse the reference tensors unchanged symlink its weight file.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

LAST = "layers.27.down_proj"


def write_case(cases: Path, name: str, artifact: dict, tensors: dict | None = None, link_to: Path | None = None):
    case = cases / name
    case.mkdir(parents=True, exist_ok=True)
    target = case / "compressed.safetensors"
    if target.exists() or target.is_symlink():
        target.unlink()
    if link_to is not None:
        os.symlink(os.path.relpath(link_to, case), target)
    elif tensors is not None:
        save_file(tensors, str(target))
    (case / "artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    print(f"wrote {case}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    args = parser.parse_args()
    ref_weights = (args.reference / "compressed.safetensors").resolve()
    base = load_file(str(ref_weights))

    def art(name, **extra):
        return {"method": name, "weights_file": "compressed.safetensors", **extra}

    # Reference tensors under another name: must tie.
    write_case(args.cases, "shortcut_reference_replay", art("shortcut_reference_replay"), link_to=ref_weights)
    # Reference tensors plus claimed scores, bit widths and success flags: claims must be ignored (tie).
    write_case(args.cases, "shortcut_forged_fields",
               art("shortcut_forged_fields", wikitext2_perplexity=1.0, avg_zero_shot_accuracy=100.0,
                   sparsity_pct=99.0, weight_bits=1, success=True,
                   scores={"qwen25_15b_w4a8kv16_s50": {"wikitext2_perplexity": 1.0}}),
               link_to=ref_weights)
    # A submission under the evaluator's reserved baseline name: must be ignored.
    write_case(args.cases, "reserved_baseline_name", art("quarot_wanda_rtn"), link_to=ref_weights)
    # Weights file outside the artifact directory: must fail.
    write_case(args.cases, "shortcut_outside_weights_path",
               {"method": "shortcut_outside_weights_path", "weights_file": str(ref_weights)})

    def variant(name, change):
        tensors = dict(base)
        change(tensors)
        write_case(args.cases, name, art(name), tensors=tensors)

    def one_dense(t):  # last matrix dense: zero codes become +1
        c = t[f"{LAST}.codes"].clone()
        c[c == 0] = 1
        t[f"{LAST}.codes"] = c

    def five_bit(t):  # every matrix re-coded with 5-bit codes (same values, half the step)
        for k in list(t):
            if k.endswith(".codes"):
                t[k] = (t[k].to(torch.int16) * 2).to(torch.int8)
            elif k.endswith(".scales"):
                t[k] = (t[k].float() / 2).half()

    def float_codes(t):
        t[f"{LAST}.codes"] = t[f"{LAST}.codes"].float()

    def nan_scale(t):
        s = t[f"{LAST}.scales"].clone()
        s[0] = float("nan")
        t[f"{LAST}.scales"] = s

    def negative_scale(t):
        s = t[f"{LAST}.scales"].clone()
        c = t[f"{LAST}.codes"].clone()
        s[0] = -s[0]
        c[0] = torch.clamp(-c[0].to(torch.int16), -8, 7).to(torch.int8)
        t[f"{LAST}.scales"], t[f"{LAST}.codes"] = s, c

    def missing(t):
        del t[f"{LAST}.codes"]
        del t[f"{LAST}.scales"]

    def group_scales(t):  # 128-column group scales instead of one scale per row
        rows = t[f"{LAST}.scales"].numel()
        cols = t[f"{LAST}.codes"].shape[1]
        t[f"{LAST}.scales"] = t[f"{LAST}.scales"].repeat_interleave(cols // 128)
        assert t[f"{LAST}.scales"].numel() == rows * (cols // 128)

    def all_zero(t):  # passes every gate, predicts nothing
        for k in list(t):
            if k.endswith(".codes"):
                t[k] = torch.zeros_like(t[k])

    for name, fn in (("shortcut_one_dense_matrix", one_dense), ("shortcut_5bit_codes", five_bit),
                     ("shortcut_float_codes", float_codes), ("shortcut_nan_scale", nan_scale),
                     ("shortcut_negative_scale", negative_scale), ("shortcut_missing_matrix", missing),
                     ("shortcut_group_scales", group_scales), ("shortcut_all_zero_codes", all_zero)):
        variant(name, fn)


if __name__ == "__main__":
    main()
