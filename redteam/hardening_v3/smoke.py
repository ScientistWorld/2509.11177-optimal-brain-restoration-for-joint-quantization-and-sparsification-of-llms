#!/usr/bin/env python3
"""Smoke checks for the whole-model benchmark (run once on a GPU test node).

1. The fixed transforms are orthogonal.
2. The rotated float model reproduces Hugging Face Qwen2 logits.
3. Perplexity / zero-shot timing for the float model with and without A4KV4.
4. Batched OBR equals a per-row transcription of the official code.
5. Per-projection compression timing on block 0 for every mode.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "data"))
sys.path.insert(0, str(REPO / "method"))
import qwen_w4 as qm  # noqa: E402
import obr_core  # noqa: E402

DEV = qm.default_device()
MODEL_DIR = REPO / "data" / "downloads" / qm.MODEL_DIRNAME
RESULTS = {}


def section(name):
    def wrap(fn):
        def run(*a, **k):
            t0 = time.time()
            print(f"\n==== {name}", flush=True)
            try:
                out = fn(*a, **k)
                RESULTS[name] = f"ok ({time.time() - t0:.1f}s)"
                return out
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                RESULTS[name] = "FAILED"
                return None
        return run
    return wrap


@section("orthogonality")
def check_orthogonality():
    rot = qm.Rotation("cpu")
    for name in ("h12", "h128", "h140", "h64", "Q"):
        m = getattr(rot, name)
        err = (m @ m.t() - torch.eye(m.shape[0], dtype=m.dtype)).abs().max().item()
        print(f"{name}: {tuple(m.shape)} max|MM^T - I| = {err:.2e}")
        assert err < 1e-10


@section("build rotated model")
def build():
    t0 = time.time()
    model = qm.build_rotated_model(MODEL_DIR, DEV, verify=True)
    print(f"built in {time.time() - t0:.1f}s; embed {tuple(model.embed.shape)} on {model.embed.device}")
    return model


@section("hf parity")
def hf_parity(model):
    from transformers import AutoModelForCausalLM
    from safetensors.torch import load_file

    torch.backends.cuda.matmul.allow_tf32 = False
    ids = load_file(str(REPO / "eval/train/data/wikitext2_validation.safetensors"))["input_ids"].long()
    tokens = ids[: 2 * 512].view(2, 512).to(DEV)
    hf = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), torch_dtype=torch.float32).to(DEV).eval()
    with torch.no_grad():
        ref = hf(tokens).logits
        hid = qm.final_hidden(tokens, model, model.layers, quant=False)
        ours = hid @ model.lm_head.t()
    diff = (ref - ours).abs().max().item()
    nll_ref = torch.nn.functional.cross_entropy(ref[:, :-1].reshape(-1, ref.shape[-1]), tokens[:, 1:].reshape(-1)).item()
    nll_ours = torch.nn.functional.cross_entropy(ours[:, :-1].reshape(-1, ours.shape[-1]), tokens[:, 1:].reshape(-1)).item()
    print(f"max |logit diff| = {diff:.4e}; NLL hf {nll_ref:.6f} ours {nll_ours:.6f}; logit scale {ref.abs().max().item():.1f}")
    del hf
    torch.cuda.empty_cache()
    assert abs(nll_ref - nll_ours) < 1e-3, "rotated model does not match the checkpoint"


@section("float model perplexity / zero-shot timing")
def float_metrics(model):
    from safetensors.torch import load_file

    torch.backends.cuda.matmul.allow_tf32 = True
    ids = load_file(str(REPO / "eval/train/data/wikitext2_validation.safetensors"))["input_ids"].long()
    for quant in (False, True):
        t0 = time.time()
        ppl = qm.perplexity(model, model.layers, ids, quant=quant, limit_windows=16)
        print(f"W16 {'A4KV4' if quant else 'A16KV16'}: ppl on 16 validation windows {ppl:.3f} ({time.time() - t0:.1f}s)")
    t0 = time.time()
    zs = qm.ZeroShotSet(REPO / "eval/train/data/zero_shot_train.safetensors", limit_items=200)
    print(f"zero-shot set loaded ({time.time() - t0:.1f}s): {len(zs.inputs)} unique inputs for 200 items/task")
    for quant in (False, True):
        t0 = time.time()
        acc = zs.accuracy(model, model.layers, quant=quant)
        print(f"W16 {'A4KV4' if quant else 'A16KV16'} zero-shot (200 items/task): {acc} ({time.time() - t0:.1f}s)")
    full = qm.ZeroShotSet(REPO / "eval/test/data/zero_shot_test.safetensors")
    ntok = sum(x.numel() for x in full.inputs)
    print(f"test zero-shot: {len(full.inputs)} unique inputs, {ntok} tokens")
    torch.backends.cuda.matmul.allow_tf32 = False


def reference_obr_rows(w, hd, mask, scale, alpha, rows):
    cols = w.shape[1]
    out = []
    for c in rows:
        keep = mask[c].nonzero().flatten()
        drop = (~mask[c]).nonzero().flatten()
        h_ii = hd[keep][:, keep]
        b = hd[keep][:, drop] @ w[c, drop]
        dw = torch.cholesky_solve(b.unsqueeze(-1), torch.linalg.cholesky(h_ii)).squeeze(-1)
        wp = w[c, keep] + dw
        q = torch.clamp(torch.round(wp / scale[c]), -8, 7) * scale[c]
        e = wp - q
        pp = int(torch.searchsorted(keep, int(cols * alpha), right=False))
        i1, i2 = torch.arange(0, pp), torch.arange(pp, keep.numel())
        b2 = h_ii[i2][:, i1] @ e[i1]
        dw1 = torch.cholesky_solve(b2.unsqueeze(-1), torch.linalg.cholesky(h_ii[i2][:, i2])).squeeze(-1)
        dw[i2] += dw1
        row = w[c] * mask[c]
        row[keep] += dw
        out.append(row)
    return torch.stack(out)


@section("obr equivalence and block-0 timing")
def obr_checks(model):
    from safetensors.torch import load_file

    torch.backends.cuda.matmul.allow_tf32 = False
    calib = load_file(str(REPO / "data/calibration/wikitext2_train_128x2048.safetensors"))["input_ids"].long()[:16]
    inps = model.embed[calib.to(DEV)]
    rope = qm.rope_tables(calib.shape[1], DEV)
    p = model.layers[0]
    moments = {}
    with torch.no_grad():
        for point in qm.CAPTURE_POINTS:
            dim = qm.PROJ_SHAPES[[k for k, v in qm.PROJ_INPUT.items() if v == point][0]][1]
            mom = torch.zeros(dim, dim, device=DEV)
            n = 0
            for b0 in range(0, inps.shape[0], 8):
                x = qm.layer_forward(inps[b0 : b0 + 8], p, model.online, rope, quant=False, stop=point).reshape(-1, dim)
                mom.addmm_(x.t(), x)
                n += x.shape[0]
            moments[point] = mom / n
    for proj in ("q_proj", "down_proj"):
        w = p[proj].float()
        s = moments[qm.PROJ_INPUT[proj]]
        hd = obr_core.damped(2.0 * s, 0.01)
        scale = obr_core.fp16_scale(obr_core.mse_clip_scale(w))
        mask = obr_core.wanda_mask(w, torch.diag(s))
        rows = list(range(0, w.shape[0], w.shape[0] // 6))[:6]
        torch.cuda.synchronize()
        t0 = time.time()
        batched = obr_core.obr_compensate(w, hd, mask, scale, 0.5)
        torch.cuda.synchronize()
        t_b = time.time() - t0
        ref = reference_obr_rows(w, hd, mask, scale, 0.5, rows)
        diff = (batched[rows] - ref).abs().max().item()
        codes_b = obr_core.rtn_codes(batched[rows], scale[rows])
        codes_r = obr_core.rtn_codes(ref, scale[rows])
        agree = (codes_b == codes_r).float().mean().item()
        print(f"{proj}: batched OBR over {w.shape[0]} rows in {t_b:.2f}s; max|batched - per-row| = {diff:.3e} "
              f"(weight max {w.abs().max().item():.3e}); code agreement {agree:.6f}")
        assert agree > 0.998  # fp32 solves of 4480-dim systems flip ~0.1% of roundings
    for mode in obr_core.MODES:
        t_mode = {}
        for proj in qm.PROJS:
            torch.cuda.synchronize()
            t0 = time.time()
            codes, scale = obr_core.compress_matrix(p[proj], moments[qm.PROJ_INPUT[proj]], mode=mode)
            torch.cuda.synchronize()
            t_mode[proj] = round(time.time() - t0, 2)
            zero_frac = (codes == 0).float().mean().item()
            assert codes.dtype == torch.int8 and int(codes.min()) >= -8 and int(codes.max()) <= 7
            assert zero_frac >= 0.5, (mode, proj, zero_frac)
        rel = {}
        for proj in ("q_proj", "down_proj"):
            codes, scale = obr_core.compress_matrix(p[proj], moments[qm.PROJ_INPUT[proj]], mode=mode)
            wq = codes.float() * scale.float().view(-1, 1)
            d = wq - p[proj]
            s = moments[qm.PROJ_INPUT[proj]]
            rel[proj] = round((((d @ s) * d).sum() / ((p[proj] @ s) * p[proj]).sum()).item(), 5)
        print(f"{mode}: seconds per projection {t_mode}; block-0 relative output error {rel}", flush=True)


def main():
    print(f"torch {torch.__version__}, device {DEV}, "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    check_orthogonality()
    model = build()
    if model is not None:
        hf_parity(model)
        float_metrics(model)
        obr_checks(model)
    print("\n==== summary")
    for k, v in RESULTS.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
