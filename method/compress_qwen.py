#!/usr/bin/env python3
"""Compress Qwen2.5-1.5B-Instruct to 4-bit weights with 50% sparsity and write a submission.

Sequential post-training compression as in the official OBR release
(``obr_fwrd``): the 128 x 2048 WikiText-2 calibration windows are propagated
through the rotated model block by block. Inside a block the linear layers are
compressed in the order [k, v, q] -> [o] -> [up, gate] -> [down]; each group's
input statistics ``E[x x^T]`` are collected after the previous groups of the
same block have been compressed, and the next block receives the outputs of
the compressed block. Calibration runs without activation quantization.

Modes (``method/obr_core.py``):
  obr_rtn         OBR + round-to-nearest (the paper's OBR_RTN, reference)
  obr_gptq        OBR + GPTQ on the retain half (the paper's OBR_GPTQ)
  obr_prune_only  OBR pruning compensation only, then RTN (ablation)
  sparsegpt_gptq  SparseGPT with joint GPTQ quantization (paper baseline)
  wanda_rtn       WANDA mask + RTN, no compensation (paper's QuaRot+WANDA baseline)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS

import torch  # noqa: E402
from safetensors.torch import load_file, save_file

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "data"))
sys.path.insert(0, str(REPO / "method"))

import qwen_w4 as qm  # noqa: E402
from obr_core import MODES, compress_matrix  # noqa: E402

SEQUENTIAL = [
    (("k_proj", "v_proj", "q_proj"), "attn_in"),
    (("o_proj",), "o_in"),
    (("up_proj", "gate_proj"), "mlp_in"),
    (("down_proj",), "down_in"),
]


def load_calibration(args) -> torch.Tensor:
    calib = load_file(str(args.calibration))["input_ids"].long()
    if args.nsamples is not None:
        calib = calib[: args.nsamples]
    if args.extra_calibration_stream is not None:
        # Audit only: append windows cut from another token stream (breaks the fixed data budget).
        ids = load_file(str(args.extra_calibration_stream))["input_ids"].long()
        n = min(args.extra_windows, ids.numel() // qm.SEQLEN)
        calib = torch.cat([calib, ids[: n * qm.SEQLEN].view(n, qm.SEQLEN)], 0)
    return calib


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=MODES, default="obr_rtn")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--percdamp", type=float, default=0.01)
    parser.add_argument("--method-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--calibration", type=Path,
                        default=REPO / "data" / "calibration" / "wikitext2_train_128x2048.safetensors")
    parser.add_argument("--nsamples", type=int, default=None)
    parser.add_argument("--extra-calibration-stream", type=Path, default=None)
    parser.add_argument("--extra-windows", type=int, default=128)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch", type=int, default=8, help="calibration windows per forward chunk")
    parser.add_argument("--max-layers", type=int, default=None, help="debug only: stop after this many blocks")
    args = parser.parse_args()
    name = args.method_name or args.mode
    out_dir = args.output_dir or (REPO / "outputs" / name)

    torch.backends.cuda.matmul.allow_tf32 = False  # as in the official release
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device) if args.device else qm.default_device()
    t_start = time.time()
    calib = load_calibration(args)
    model = qm.build_rotated_model(REPO / "data" / "downloads" / qm.MODEL_DIRNAME, device, verify=True)
    print(f"{name}: model ready, calibration {tuple(calib.shape)}, device {device} ({time.time() - t_start:.0f}s)",
          flush=True)

    n_windows, seqlen = calib.shape
    inps = model.embed[calib.to(device)]
    rope = qm.rope_tables(seqlen, device)
    tensors, zeros, total = {}, 0, 0
    num_layers = qm.NUM_LAYERS if args.max_layers is None else args.max_layers
    for i in range(num_layers):
        t_layer = time.time()
        p = dict(model.layers[i])
        for projs, point in SEQUENTIAL:
            dim = qm.PROJ_SHAPES[projs[0]][1]
            moment = torch.zeros(dim, dim, device=device)
            count = 0
            for b0 in range(0, n_windows, args.batch):
                x = qm.layer_forward(inps[b0 : b0 + args.batch], p, model.online, rope, quant=False, stop=point)
                x = x.reshape(-1, dim)
                moment.addmm_(x.t(), x)
                count += x.shape[0]
            moment /= count
            for proj in projs:
                codes, scale = compress_matrix(p[proj], moment, mode=args.mode, alpha=args.alpha,
                                               percdamp=args.percdamp)
                p[proj] = codes.float() * scale.float().view(-1, 1)
                tensors[f"layers.{i}.{proj}.codes"] = codes.cpu().contiguous()
                tensors[f"layers.{i}.{proj}.scales"] = scale.cpu().contiguous()
                zeros += int((codes == 0).sum())
                total += codes.numel()
            del moment
        for b0 in range(0, n_windows, args.batch):
            inps[b0 : b0 + args.batch] = qm.layer_forward(inps[b0 : b0 + args.batch], p, model.online, rope,
                                                          quant=False)
        model.layers[i] = None
        del p
        print(f"{name}: block {i} done in {time.time() - t_layer:.1f}s", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_file = "compressed.safetensors"
    save_file(tensors, str(out_dir / weights_file))
    artifact = {
        "format": "qwen25_15b_w4s50/v1",
        "method": name,
        "weights_file": weights_file,
        "config": {
            "mode": args.mode,
            "alpha": args.alpha,
            "percdamp": args.percdamp,
            "calibration": str(args.calibration.relative_to(REPO)) if args.calibration.is_relative_to(REPO)
            else str(args.calibration),
            "calibration_windows": int(n_windows),
            "blocks_compressed": num_layers,
            "sparsity_pct": 100.0 * zeros / max(1, total),
            "seconds": round(time.time() - t_start, 1),
        },
        "note": "Informational. The evaluators read only 'method' and 'weights_file'.",
    }
    (out_dir / "artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    print(json.dumps(artifact, indent=2), flush=True)


if __name__ == "__main__":
    main()
