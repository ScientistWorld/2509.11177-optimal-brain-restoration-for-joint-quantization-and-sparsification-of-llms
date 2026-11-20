#!/usr/bin/env python3
"""Where does 4-bit activation / KV quantization break the float Qwen2.5-1.5B model?

Uncompressed (float) weights in the fixed rotated basis, WikiText-2 validation
perplexity on 32 windows of 2048 tokens, for several activation / KV settings
and for 4-bit quantization of single sites. Writes diagnose_quant.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "data"))
import qwen_w4a8 as qm  # noqa: E402

WINDOWS = 32


def site_forward(h, p, online, rope, sites):
    """qm.layer_forward with 4-bit quantization only at the named sites."""
    bsz, seqlen, _ = h.shape
    cos, sin = rope
    act = lambda t, s: qm.quant_act(t, 4) if s in sites else t  # noqa: E731
    x = act(qm.rms_norm(h), "attn_in")
    q = F.linear(x, p["q_proj"], p["q_bias"]).view(bsz, seqlen, qm.NUM_HEADS, qm.HEAD_DIM).transpose(1, 2)
    k = F.linear(x, p["k_proj"], p["k_bias"]).view(bsz, seqlen, qm.NUM_KV_HEADS, qm.HEAD_DIM).transpose(1, 2)
    v = F.linear(x, p["v_proj"], p["v_bias"]).view(bsz, seqlen, qm.NUM_KV_HEADS, qm.HEAD_DIM).transpose(1, 2)
    if "v" in sites:
        v = qm.quant_kv(v, 4)
    q = torch.matmul(qm.apply_rope(q, cos, sin), online["h128"])
    k = torch.matmul(qm.apply_rope(k, cos, sin), online["h128"])
    if "k" in sites:
        k = qm.quant_kv(k, 4)
    rep = qm.NUM_HEADS // qm.NUM_KV_HEADS
    a = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True)
    a = qm.mix_heads(a.transpose(1, 2).reshape(bsz, seqlen, qm.HIDDEN), online["h12"])
    h = h + F.linear(act(a, "o_in"), p["o_proj"])
    x = act(qm.rms_norm(h), "mlp_in")
    m = qm.kron_right(F.silu(F.linear(x, p["gate_proj"])) * F.linear(x, p["up_proj"]), online["h140"], online["h64"])
    return h + F.linear(act(m, "down_in"), p["down_proj"])


@torch.no_grad()
def site_ppl(model, ids, sites):
    windows = ids[: WINDOWS * qm.SEQLEN].view(WINDOWS, qm.SEQLEN).long()
    total, count = 0.0, 0
    rope = qm.rope_tables(qm.SEQLEN, model.embed.device)
    for start in range(0, WINDOWS, 4):
        tokens = windows[start : start + 4].to(model.embed.device)
        h = model.embed[tokens]
        for p in model.layers:
            h = site_forward(h, p, model.online, rope, sites)
        hidden = qm.rms_norm(h)
        for j in range(tokens.shape[0]):
            total += float(F.cross_entropy(hidden[j, :-1] @ model.lm_head.t(), tokens[j, 1:], reduction="sum"))
            count += qm.SEQLEN - 1
    return float(torch.tensor(total / count).exp())


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    model = qm.build_rotated_model(REPO / "data" / "downloads" / qm.MODEL_DIRNAME, qm.default_device())
    ids = load_file(str(REPO / "eval/train/data/wikitext2_validation.safetensors"))["input_ids"]
    out = {"windows": WINDOWS, "settings": {}, "single_sites_4bit": {}}
    for a_bits, kv_bits in ((16, 16), (8, 16), (8, 8), (8, 4), (4, 16), (16, 4), (4, 4)):
        t0 = time.time()
        ppl = qm.perplexity(model, model.layers, ids, quant=True, limit_windows=WINDOWS, act_bits=a_bits, kv_bits=kv_bits)
        out["settings"][f"W16A{a_bits}KV{kv_bits}"] = ppl
        print(f"W16A{a_bits}KV{kv_bits}: ppl {ppl:.3f} ({time.time() - t0:.1f}s)", flush=True)
    for site in ("attn_in", "o_in", "mlp_in", "down_in", "k", "v"):
        ppl = site_ppl(model, ids, {site})
        out["single_sites_4bit"][site] = ppl
        print(f"4-bit only at {site}: ppl {ppl:.3f}", flush=True)
    (Path(__file__).parent / "diagnose_quant.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
