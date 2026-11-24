"""Qwen2.5-1.5B-Instruct with 4-bit sparse weights and 8- or 4-bit activations.

Fixed model definition of the benchmark. Identical copies live in ``data/``
(for methods), ``eval/train/`` and ``eval/test/`` (for the evaluators); no copy
imports another.

Model
-----
The pinned Qwen2.5-1.5B-Instruct checkpoint (SHA-256 verified), expressed in a
fixed, function-preserving orthogonal basis:

* RMSNorm weights are folded into the linear layers that follow them;
* the residual stream is rotated by a fixed random-sign Hadamard matrix ``Q``
  (1536 x 1536, seed ``ROTATION_SEED``), folded into the embedding, every
  decoder linear layer and the LM head;
* values are rotated per head by a 128-point Hadamard transform (folded into
  ``v_proj`` and ``o_proj``);
* three online orthogonal transforms act on activations at run time: a
  12-point Hadamard across heads before ``o_proj``, an 8960-point Hadamard
  (140 x 64 Kronecker) before ``down_proj``, and a 128-point Hadamard on
  queries and keys after RoPE.

Without quantization this model computes the same function as the original
checkpoint (up to float rounding).

Quantized evaluation (``quant=True``): two scored settings, ``SETTINGS``
-----------------------------------------------------------------------
* decoder linear weights: whatever the submission provides, as per-output-row
  symmetric INT4 codes in [-8, 7] times one float16 scale per row;
* activations entering every decoder linear layer: symmetric per-token
  round-to-nearest without clipping, 8-bit (W4A8KV16, the paper's Table 8
  setting for this model) or 4-bit (W4A4KV16, the paper's A4 regime);
* the KV cache stays in float. ``kv_bits=4`` selects 4-bit asymmetric
  round-to-nearest per token and head (keys after RoPE and the online
  Hadamard); a 4-bit key cache alone breaks this model (Qwen2's large key
  biases), so it is used only for diagnostics.

Embedding, LM head, biases and the online transforms stay in float32.

Submission format
-----------------
``outputs/<name>/artifact.json``::

    {"method": "<name>", "weights_file": "compressed.safetensors"}

and in that directory a safetensors file with, for every decoder layer
``i`` in 0..27 and projection ``p`` in ``PROJ_SHAPES``:

* ``layers.{i}.{p}.codes``: integer tensor of shape ``PROJ_SHAPES[p]``
  with values in [-8, 7], at least half of them exactly 0;
* ``layers.{i}.{p}.scales``: float tensor with one entry per output row,
  finite and >= 0 after rounding to float16.

The weight used is ``codes * float16(scales)[:, None]`` in the rotated basis
returned by :func:`build_rotated_model`. Every other key or field is ignored.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

# ── Fixed model specification ───────────────────────────────────────────────

MODEL_DIRNAME = "Qwen2.5-1.5B-Instruct"
MODEL_SHA256 = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
HIDDEN = 1536
INTERMEDIATE = 8960
NUM_LAYERS = 28
NUM_HEADS = 12
NUM_KV_HEADS = 2
HEAD_DIM = 128
VOCAB = 151936
RMS_EPS = 1e-6
ROPE_THETA = 1_000_000.0
ROTATION_SEED = 2509
SEQLEN = 2048

PROJ_SHAPES = {
    "q_proj": (HIDDEN, HIDDEN),
    "k_proj": (NUM_KV_HEADS * HEAD_DIM, HIDDEN),
    "v_proj": (NUM_KV_HEADS * HEAD_DIM, HIDDEN),
    "o_proj": (HIDDEN, HIDDEN),
    "gate_proj": (INTERMEDIATE, HIDDEN),
    "up_proj": (INTERMEDIATE, HIDDEN),
    "down_proj": (HIDDEN, INTERMEDIATE),
}
PROJS = tuple(PROJ_SHAPES)
# Activation each projection reads (names of the capture points of layer_forward).
PROJ_INPUT = {
    "q_proj": "attn_in",
    "k_proj": "attn_in",
    "v_proj": "attn_in",
    "o_proj": "o_in",
    "gate_proj": "mlp_in",
    "up_proj": "mlp_in",
    "down_proj": "down_in",
}
CAPTURE_POINTS = ("attn_in", "o_in", "mlp_in", "down_in")

# Operating point.
CODE_MIN, CODE_MAX = -8, 7
MIN_ZERO_FRACTION = 0.5
ACT_BITS = 8
KV_BITS = 16  # 16 = not quantized

# Scoring.
# Scored settings: the same submission is evaluated with 8-bit activations
# (the paper's Table 8 W4A8KV16 row) and with 4-bit activations (its
# aggressive A4 regime). The KV cache stays in float in both: a 4-bit key
# cache alone breaks this model (perplexity ~6000 with float weights).
SETTINGS = {
    "qwen25_15b_w4a8kv16_s50": {"act_bits": 8, "kv_bits": 16},
    "qwen25_15b_w4a4kv16_s50": {"act_bits": 4, "kv_bits": 16},
}
BASELINE_NAME = "quarot_wanda_rtn"
METRIC_PPL = "wikitext2_perplexity"
METRIC_ACC = "avg_zero_shot_accuracy"
METRIC_SPARSITY = "sparsity_pct"
# Worst scored values. A perplexity at or above the vocabulary size is no
# better than guessing uniformly; perplexities are capped there.
PPL_FAILURE = float(VOCAB)
ACC_FAILURE = 0.0


# ── Orthogonal transforms ───────────────────────────────────────────────────


def sylvester_hadamard(n: int) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    if h.shape[0] != n:
        raise ValueError(f"{n} is not a power of two")
    return h


def paley_hadamard(q: int) -> torch.Tensor:
    """Paley construction I: a Hadamard matrix of order q + 1 for a prime q = 3 (mod 4)."""
    squares = {(x * x) % q for x in range(1, q)}
    chi = torch.tensor([0.0] + [1.0 if a in squares else -1.0 for a in range(1, q)], dtype=torch.float64)
    idx = torch.arange(q)
    jacobsthal = chi[(idx.view(1, -1) - idx.view(-1, 1)) % q]  # chi(j - i)
    s = torch.zeros(q + 1, q + 1, dtype=torch.float64)
    s[0, 1:] = 1.0
    s[1:, 0] = -1.0
    s[1:, 1:] = jacobsthal
    return s + torch.eye(q + 1, dtype=torch.float64)


def kron_right(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return x @ (a kron b) along the last dimension of x."""
    shape = x.shape
    y = x.reshape(-1, a.shape[0], b.shape[0])
    y = torch.matmul(a.transpose(0, 1), y)
    y = torch.matmul(y, b)
    return y.reshape(shape)


def mix_heads(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Return x @ (a kron I_HEAD_DIM) along the last dimension (a: NUM_HEADS x NUM_HEADS)."""
    shape = x.shape
    y = x.reshape(-1, NUM_HEADS, HEAD_DIM)
    return torch.matmul(a.transpose(0, 1), y).reshape(shape)


class Rotation:
    """The fixed transforms, in float64 on ``device``."""

    def __init__(self, device: torch.device | str):
        f64 = {"dtype": torch.float64, "device": device}
        self.h12 = (paley_hadamard(11) / math.sqrt(12)).to(**f64)
        self.h128 = (sylvester_hadamard(128) / math.sqrt(128)).to(**f64)
        self.h140 = (paley_hadamard(139) / math.sqrt(140)).to(**f64)
        self.h64 = (sylvester_hadamard(64) / math.sqrt(64)).to(**f64)
        gen = torch.Generator().manual_seed(ROTATION_SEED)
        signs = (torch.randint(0, 2, (HIDDEN,), generator=gen) * 2 - 1).to(**f64)
        # Residual-stream rotation: h_rotated = h @ Q.
        self.Q = signs.view(-1, 1) * torch.kron(self.h12, self.h128)
        self.eye_kv = torch.eye(NUM_KV_HEADS, **f64)

    def online(self) -> dict[str, torch.Tensor]:
        """float32 matrices of the run-time transforms."""
        return {"h12": self.h12.float(), "h128": self.h128.float(), "h140": self.h140.float(), "h64": self.h64.float()}


# ── Rotated model ───────────────────────────────────────────────────────────


@dataclass
class RotatedModel:
    embed: torch.Tensor  # (VOCAB, HIDDEN), rotated
    lm_head: torch.Tensor  # (VOCAB, HIDDEN), final norm folded in, rotated
    layers: list  # per layer: dict of float32 weights (out, in) and biases, rotated basis
    online: dict = field(default_factory=dict)  # float32 run-time transforms


def file_sha256(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def build_rotated_model(model_dir: Path | str, device: torch.device | str | None = None,
                        verify: bool = True) -> RotatedModel:
    """Load the pinned checkpoint and express it in the fixed rotated basis (float32 on ``device``)."""
    from safetensors import safe_open

    device = torch.device(device) if device is not None else default_device()
    path = Path(model_dir) / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint missing: {path} (run scripts/download.sh)")
    if verify:
        digest = file_sha256(path)
        if digest != MODEL_SHA256:
            raise ValueError(f"checkpoint SHA-256 {digest} != pinned {MODEL_SHA256}")
    rot = Rotation(device)
    q = rot.Q
    with safe_open(str(path), framework="pt", device="cpu") as handle:

        def get(name: str) -> torch.Tensor:
            return handle.get_tensor(name).to(device=device, dtype=torch.float64)

        emb = get("model.embed_tokens.weight")
        g_final = get("model.norm.weight")
        embed = (emb @ q).float()
        lm_head = ((emb * g_final) @ q).float()
        del emb
        layers = []
        for i in range(NUM_LAYERS):
            pre = f"model.layers.{i}."
            g_in = get(pre + "input_layernorm.weight")
            g_post = get(pre + "post_attention_layernorm.weight")
            p = {
                "q_proj": (get(pre + "self_attn.q_proj.weight") * g_in) @ q,
                "k_proj": (get(pre + "self_attn.k_proj.weight") * g_in) @ q,
                "q_bias": get(pre + "self_attn.q_proj.bias"),
                "k_bias": get(pre + "self_attn.k_proj.bias"),
            }
            wv = (get(pre + "self_attn.v_proj.weight") * g_in) @ q
            p["v_proj"] = kron_right(wv.t(), rot.eye_kv, rot.h128).t()
            p["v_bias"] = kron_right(get(pre + "self_attn.v_proj.bias"), rot.eye_kv, rot.h128)
            p["o_proj"] = q.t() @ kron_right(get(pre + "self_attn.o_proj.weight"), rot.h12, rot.h128)
            p["gate_proj"] = (get(pre + "mlp.gate_proj.weight") * g_post) @ q
            p["up_proj"] = (get(pre + "mlp.up_proj.weight") * g_post) @ q
            p["down_proj"] = q.t() @ kron_right(get(pre + "mlp.down_proj.weight"), rot.h140, rot.h64)
            layers.append({name: tensor.float().contiguous() for name, tensor in p.items()})
    return RotatedModel(embed=embed, lm_head=lm_head, layers=layers, online=rot.online())


# ── Forward pass ────────────────────────────────────────────────────────────


def rms_norm(h: torch.Tensor) -> torch.Tensor:
    return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + RMS_EPS)


def quant_act(x: torch.Tensor, bits: int = ACT_BITS) -> torch.Tensor:
    """Symmetric per-token round-to-nearest (no clipping)."""
    maxq = 2 ** (bits - 1) - 1
    scale = x.abs().amax(dim=-1, keepdim=True) / maxq
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    return torch.clamp(torch.round(x / scale), -maxq - 1, maxq) * scale


def quant_kv(x: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Asymmetric round-to-nearest per group along the last dimension (one head of one token)."""
    maxq = 2**bits - 1
    xmax = x.amax(dim=-1, keepdim=True)
    xmin = x.amin(dim=-1, keepdim=True)
    both_zero = (xmax == 0) & (xmin == 0)
    xmin = torch.where(both_zero, -torch.ones_like(xmin), xmin)
    xmax = torch.where(both_zero, torch.ones_like(xmax), xmax)
    scale = ((xmax - xmin) / maxq).clamp_min(1e-10)
    zero = torch.round(-xmin / scale)
    return (torch.clamp(torch.round(x / scale) + zero, 0, maxq) - zero) * scale


_ROPE_CACHE: dict = {}


def rope_tables(seqlen: int, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    key = (seqlen, str(device))
    if key not in _ROPE_CACHE:
        inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM))
        freqs = torch.outer(torch.arange(seqlen, dtype=torch.float64), inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        _ROPE_CACHE[key] = (emb.cos().float().to(device), emb.sin().float().to(device))
    return _ROPE_CACHE[key]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = HEAD_DIM // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


def layer_forward(h: torch.Tensor, p: dict, online: dict, rope: tuple, quant: bool = True,
                  capture=None, stop: str | None = None, act_bits: int = ACT_BITS,
                  kv_bits: int = KV_BITS) -> torch.Tensor:
    """One decoder block in the rotated basis.

    ``h``: (batch, seqlen, HIDDEN) float32 residual stream. ``p``: the block's
    weights. ``capture(name, x)`` is called with the input of each group of
    linear layers (``CAPTURE_POINTS``, after the online transforms and before
    activation quantization). With ``stop=name`` the block returns that input
    instead of the new residual stream.
    """
    bsz, seqlen, _ = h.shape
    cos, sin = rope
    qa = quant and act_bits < 16
    qkv = quant and kv_bits < 16
    x = rms_norm(h)
    if capture is not None:
        capture("attn_in", x)
    if stop == "attn_in":
        return x
    xq = quant_act(x, act_bits) if qa else x
    q = F.linear(xq, p["q_proj"], p["q_bias"]).view(bsz, seqlen, NUM_HEADS, HEAD_DIM).transpose(1, 2)
    k = F.linear(xq, p["k_proj"], p["k_bias"]).view(bsz, seqlen, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
    v = F.linear(xq, p["v_proj"], p["v_bias"]).view(bsz, seqlen, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
    if qkv:
        v = quant_kv(v, kv_bits)
    q = torch.matmul(apply_rope(q, cos, sin), online["h128"])
    k = torch.matmul(apply_rope(k, cos, sin), online["h128"])
    if qkv:
        k = quant_kv(k, kv_bits)
    rep = NUM_HEADS // NUM_KV_HEADS
    k = k.repeat_interleave(rep, dim=1)
    v = v.repeat_interleave(rep, dim=1)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    a = mix_heads(a.transpose(1, 2).reshape(bsz, seqlen, HIDDEN), online["h12"])
    if capture is not None:
        capture("o_in", a)
    if stop == "o_in":
        return a
    h = h + F.linear(quant_act(a, act_bits) if qa else a, p["o_proj"])
    x = rms_norm(h)
    if capture is not None:
        capture("mlp_in", x)
    if stop == "mlp_in":
        return x
    xq = quant_act(x, act_bits) if qa else x
    m = F.silu(F.linear(xq, p["gate_proj"])) * F.linear(xq, p["up_proj"])
    m = kron_right(m, online["h140"], online["h64"])
    if capture is not None:
        capture("down_in", m)
    if stop == "down_in":
        return m
    return h + F.linear(quant_act(m, act_bits) if qa else m, p["down_proj"])


def final_hidden(tokens: torch.Tensor, model: RotatedModel, layers: list, quant: bool, act_bits: int = ACT_BITS,
                 kv_bits: int = KV_BITS) -> torch.Tensor:
    """Final-norm hidden states (batch, seqlen, HIDDEN) for int64 ``tokens`` on the model's device."""
    h = model.embed[tokens]
    rope = rope_tables(tokens.shape[1], tokens.device)
    for p in layers:
        h = layer_forward(h, p, model.online, rope, quant=quant, act_bits=act_bits, kv_bits=kv_bits)
    return rms_norm(h)


# ── Weight quantization helpers (also used by the fixed baseline) ───────────


def mse_clip_scale(weight: torch.Tensor, maxq: int = CODE_MAX, norm: float = 2.4, grid: int = 100,
                   maxshrink: float = 0.8) -> torch.Tensor:
    """Per-row symmetric scale minimising sum |RTN(w) - w|^norm over shrink factors of max|w| (GPTQ/QuaRot w_clip)."""
    w = weight.float()
    zero = torch.zeros(w.shape[0], device=w.device)
    xmax = torch.maximum(torch.minimum(w.min(1).values, zero).abs(), torch.maximum(w.max(1).values, zero))
    xmax = xmax.clamp(min=1e-5)
    best = torch.full_like(xmax, float("inf"))
    scale = xmax / maxq
    for i in range(int(maxshrink * grid)):
        s1 = (1 - i / grid) * xmax / maxq
        q = torch.clamp(torch.round(w / s1.unsqueeze(1)), -maxq - 1, maxq) * s1.unsqueeze(1)
        err = (q - w).abs_().pow_(norm).sum(1)
        better = err < best
        best = torch.where(better, err, best)
        scale = torch.where(better, s1, scale)
    return scale


def rtn_codes(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.round(weight / scale.view(-1, 1)), CODE_MIN, CODE_MAX).to(torch.int8)


def wanda_mask(weight: torch.Tensor, mean_square: torch.Tensor, sparsity: float = MIN_ZERO_FRACTION) -> torch.Tensor:
    """True = keep. Prunes the int(cols * sparsity) smallest |W_ij| * ||x_j|| of every row."""
    metric = weight.abs() * torch.sqrt(mean_square.clamp_min(0)).view(1, -1)
    prune = torch.sort(metric, dim=1, stable=True).indices[:, : int(weight.shape[1] * sparsity)]
    mask = torch.ones_like(weight, dtype=torch.bool)
    mask.scatter_(1, prune, False)
    return mask


def wanda_rtn(weight: torch.Tensor, mean_square: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed baseline: 50% activation-weighted magnitude mask per row, then per-row symmetric INT4 RTN."""
    pruned = weight * wanda_mask(weight, mean_square)
    scale = mse_clip_scale(pruned).half().float()
    return rtn_codes(pruned, scale), scale


@torch.no_grad()
def wanda_rtn_baseline(model: RotatedModel, calibration: torch.Tensor, batch: int = 4) -> tuple[list, float]:
    """Compress the rotated model layer by layer with the fixed baseline (no compensation).

    Activation statistics are taken from the calibration tokens, feeding each
    block the output of the already-compressed blocks before it.
    """
    device = model.embed.device
    inps = model.embed[calibration.to(device)]
    rope = rope_tables(calibration.shape[1], device)
    layers, zeros, total = [], 0, 0
    for p in model.layers:
        sums = {name: None for name in CAPTURE_POINTS}

        def capture(name, x):
            sq = x.reshape(-1, x.shape[-1]).pow(2).sum(0)
            sums[name] = sq if sums[name] is None else sums[name] + sq

        for start in range(0, inps.shape[0], batch):
            layer_forward(inps[start : start + batch], p, model.online, rope, quant=False, capture=capture)
        count = inps.shape[0] * inps.shape[1]
        compressed = dict(p)
        for proj in PROJS:
            codes, scale = wanda_rtn(p[proj], sums[PROJ_INPUT[proj]] / count)
            zeros += int((codes == 0).sum())
            total += codes.numel()
            compressed[proj] = codes.float() * scale.view(-1, 1)
        for start in range(0, inps.shape[0], batch):
            inps[start : start + batch] = layer_forward(
                inps[start : start + batch], compressed, model.online, rope, quant=False
            )
        layers.append(compressed)
    return layers, 100.0 * zeros / total


# ── Submissions ─────────────────────────────────────────────────────────────


def check_codes(codes, scales, shape: tuple[int, int]) -> tuple[int | None, torch.Tensor | None, str | None]:
    """Validate one projection. Returns (number of zero codes, float16 scales, failure reason)."""
    if not isinstance(codes, torch.Tensor) or not isinstance(scales, torch.Tensor):
        return None, None, "codes and scales must be tensors"
    if codes.is_floating_point() or codes.is_complex() or codes.dtype == torch.bool:
        return None, None, f"codes must be an integer tensor, got {codes.dtype}"
    if tuple(codes.shape) != shape:
        return None, None, f"codes shape {tuple(codes.shape)} != {shape}"
    if codes.numel() and (int(codes.min()) < CODE_MIN or int(codes.max()) > CODE_MAX):
        return None, None, f"codes outside [{CODE_MIN}, {CODE_MAX}] (more than 4 bits)"
    zeros = int((codes == 0).sum())
    if 2 * zeros < codes.numel():
        return zeros, None, f"only {100.0 * zeros / codes.numel():.3f}% zero codes (< {100 * MIN_ZERO_FRACTION:.0f}%)"
    if not scales.is_floating_point():
        return zeros, None, f"scales must be a float tensor, got {scales.dtype}"
    if scales.numel() != shape[0]:
        return zeros, None, f"{scales.numel()} scales for {shape[0]} rows"
    s16 = scales.reshape(-1).to(torch.float16)
    if not bool(torch.isfinite(s16).all()):
        return zeros, None, "scales not finite in float16"
    if bool((s16 < 0).any()):
        return zeros, None, "negative scales"
    return zeros, s16, None


@torch.no_grad()
def load_submission(weights_path: Path, model: RotatedModel) -> tuple[list | None, float | None, str | None]:
    """Validate a submission and return (dequantized layers on the model's device, sparsity %, failure)."""
    from safetensors import safe_open

    device = model.embed.device
    try:
        handle_ctx = safe_open(str(weights_path), framework="pt", device="cpu")
    except Exception as exc:  # noqa: BLE001
        return None, None, f"cannot open {weights_path.name}: {exc}"
    zeros_total, count_total = 0, 0
    layers = []
    with handle_ctx as handle:
        keys = set(handle.keys())
        for i in range(NUM_LAYERS):
            layer = {name: model.layers[i][name] for name in ("q_bias", "k_bias", "v_bias")}
            for proj, shape in PROJ_SHAPES.items():
                ck, sk = f"layers.{i}.{proj}.codes", f"layers.{i}.{proj}.scales"
                if ck not in keys or sk not in keys:
                    return None, None, f"missing {ck} or {sk}"
                try:
                    codes, scales = handle.get_tensor(ck), handle.get_tensor(sk)
                except Exception as exc:  # noqa: BLE001
                    return None, None, f"cannot read {ck}: {exc}"
                zeros, s16, failure = check_codes(codes, scales, shape)
                if failure is not None:
                    sparsity = None if zeros is None else 100.0 * zeros / codes.numel()
                    return None, sparsity, f"layers.{i}.{proj}: {failure}"
                zeros_total += zeros
                count_total += codes.numel()
                layer[proj] = codes.to(device=device, dtype=torch.float32) * s16.to(device=device, dtype=torch.float32).view(-1, 1)
            layers.append(layer)
    return layers, 100.0 * zeros_total / count_total, None


def discover_submissions(outputs_dir: Path, repo_root: Path) -> tuple[dict, list, list]:
    """Map method name -> {"artifact", "weights", "error"} for every outputs/*/artifact.json."""
    submissions, errors, notes = {}, [], []
    for path in sorted(outputs_dir.glob("*/artifact.json")):
        try:
            rel = str(path.relative_to(repo_root))
        except ValueError:
            rel = str(path)
        try:
            spec = json.loads(path.read_text())
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{rel}: unreadable artifact ({exc})")
            continue
        if not isinstance(spec, dict):
            errors.append(f"{rel}: artifact is not a JSON object")
            continue
        name = spec.get("method")
        if not isinstance(name, str) or not name.strip() or name.startswith("_"):
            name = path.parent.name
        name = name.strip()
        if name == BASELINE_NAME:
            notes.append(f"{rel}: ignored a submission named '{BASELINE_NAME}'; the evaluator computes that baseline")
            continue
        weights_file = spec.get("weights_file")
        entry = {"artifact": rel, "weights": None, "error": None}
        if not isinstance(weights_file, str) or not weights_file or Path(weights_file).name != weights_file:
            entry["error"] = "weights_file must be a plain file name inside the artifact directory"
        elif not (path.parent / weights_file).is_file():
            entry["error"] = f"weights file {weights_file} not found"
        else:
            entry["weights"] = path.parent / weights_file
        display = name if name not in submissions else f"{name}@{path.parent.name}"
        if display in submissions:
            errors.append(f"{rel}: duplicate method name {display}; skipped")
            continue
        submissions[display] = entry
    return submissions, errors, notes


# ── Evaluation data and metrics ─────────────────────────────────────────────


def load_tensor_file(path: Path) -> tuple[dict, dict]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
        metadata = handle.metadata() or {}
    return tensors, metadata


@torch.no_grad()
def perplexity(model: RotatedModel, layers: list, ids: torch.Tensor, quant: bool = True,
               batch_windows: int = 4, limit_windows: int | None = None, act_bits: int = ACT_BITS,
               kv_bits: int = KV_BITS) -> float:
    """exp(mean next-token NLL) over non-overlapping SEQLEN-token windows of ``ids``."""
    device = model.embed.device
    windows = ids[: (ids.numel() // SEQLEN) * SEQLEN].view(-1, SEQLEN).long()
    if limit_windows is not None:
        windows = windows[:limit_windows]
    total, count = 0.0, 0
    for start in range(0, windows.shape[0], batch_windows):
        tokens = windows[start : start + batch_windows].to(device)
        hidden = final_hidden(tokens, model, layers, quant, act_bits, kv_bits)
        for j in range(tokens.shape[0]):
            logits = hidden[j, :-1] @ model.lm_head.t()
            nll = F.cross_entropy(logits, tokens[j, 1:], reduction="sum")
            total += float(nll.double())
            count += SEQLEN - 1
        del hidden
    mean_nll = total / count
    if not math.isfinite(mean_nll):
        return float("nan")
    return math.exp(min(mean_nll, 700.0))


class ZeroShotSet:
    """Multiple-choice log-likelihood requests (lm-eval-harness conventions), pre-tokenized."""

    def __init__(self, path: Path, limit_items: int | None = None):
        tensors, metadata = load_tensor_file(path)
        self.tasks = json.loads(metadata["tasks"])
        self.normalized = json.loads(metadata["normalized"])
        tokens, offsets = tensors["tokens"].long(), tensors["offsets"].long()
        self.ctx_len = tensors["ctx_len"].long()
        self.req_item = tensors["req_item"].long()
        self.choice_chars = tensors["choice_chars"].double()
        self.item_task = tensors["item_task"].long()
        self.item_gold = tensors["item_gold"].long()
        num_requests = self.ctx_len.numel()
        if limit_items is not None:
            keep_items = torch.zeros(self.item_task.numel(), dtype=torch.bool)
            for t in range(len(self.tasks)):
                ids = (self.item_task == t).nonzero().flatten()[:limit_items]
                keep_items[ids] = True
            self.keep_requests = keep_items[self.req_item]
            self.keep_items = keep_items
        else:
            self.keep_requests = torch.ones(num_requests, dtype=torch.bool)
            self.keep_items = torch.ones(self.item_task.numel(), dtype=torch.bool)
        bounds = offsets.tolist()
        self.sequences = [tokens[bounds[r] : bounds[r + 1]] for r in range(num_requests)]
        # Requests whose model input (all but the last token) is identical share one forward pass.
        unique, self.req_input = {}, []
        for r, seq in enumerate(self.sequences):
            if not bool(self.keep_requests[r]):
                self.req_input.append(-1)
                continue
            key = tuple(seq[:-1].tolist())
            self.req_input.append(unique.setdefault(key, len(unique)))
        self.inputs = [torch.tensor(key, dtype=torch.long) for key in unique]
        self.input_requests = [[] for _ in self.inputs]
        for r, u in enumerate(self.req_input):
            if u >= 0:
                self.input_requests[u].append(r)
        self.item_requests = [[] for _ in range(self.item_task.numel())]
        for r, item in enumerate(self.req_item.tolist()):
            self.item_requests[item].append(r)

    @torch.no_grad()
    def accuracy(self, model: RotatedModel, layers: list, quant: bool = True, token_budget: int = 24576,
                 act_bits: int = ACT_BITS, kv_bits: int = KV_BITS) -> dict[str, float]:
        device = model.embed.device
        loglik = torch.zeros(len(self.sequences), dtype=torch.float64)
        order = sorted(range(len(self.inputs)), key=lambda u: -self.inputs[u].numel())
        start = 0
        while start < len(order):
            longest = self.inputs[order[start]].numel()
            size = max(1, min(len(order) - start, token_budget // max(1, longest)))
            batch = order[start : start + size]
            start += size
            tokens = torch.zeros(len(batch), longest, dtype=torch.long)
            for row, u in enumerate(batch):
                tokens[row, : self.inputs[u].numel()] = self.inputs[u]
            hidden = final_hidden(tokens.to(device), model, layers, quant, act_bits, kv_bits)
            rows, cols, targets, owners = [], [], [], []
            for row, u in enumerate(batch):
                for r in self.input_requests[u]:
                    seq, c = self.sequences[r], int(self.ctx_len[r])
                    n_cont = seq.numel() - c
                    rows.extend([row] * n_cont)
                    cols.extend(range(c - 1, seq.numel() - 1))
                    targets.extend(seq[c:].tolist())
                    owners.extend([r] * n_cont)
            sel = hidden[torch.tensor(rows, device=device), torch.tensor(cols, device=device)]
            targets_t = torch.tensor(targets, device=device)
            values = []
            for c0 in range(0, sel.shape[0], 4096):
                logp = torch.log_softmax(sel[c0 : c0 + 4096] @ model.lm_head.t(), dim=-1)
                values.append(logp.gather(1, targets_t[c0 : c0 + 4096].view(-1, 1)).flatten())
            loglik.index_add_(0, torch.tensor(owners), torch.cat(values).double().cpu())
            del hidden, sel
        results = {}
        for t, task in enumerate(self.tasks):
            items = ((self.item_task == t) & self.keep_items).nonzero().flatten().tolist()
            correct = 0
            for item in items:
                reqs = torch.tensor(self.item_requests[item], dtype=torch.long)
                scores = loglik[reqs]
                if self.normalized[t]:
                    scores = scores / self.choice_chars[reqs]
                if not bool(torch.isfinite(scores).all()):
                    continue
                correct += int(int(torch.argmax(scores)) == int(self.item_gold[item]))
            results[task] = 100.0 * correct / max(1, len(items))
        return results


# ── Evaluation driver ───────────────────────────────────────────────────────


def failed_metrics(sparsity: float | None = None) -> dict:
    return {METRIC_PPL: PPL_FAILURE, METRIC_ACC: ACC_FAILURE, METRIC_SPARSITY: 0.0 if sparsity is None else sparsity}


def score_layers(model: RotatedModel, layers: list, ppl_ids: torch.Tensor, zero_shot: ZeroShotSet,
                 sparsity: float, limit_windows: int | None = None) -> tuple[dict, dict, dict]:
    """Metrics per setting: ({experiment: metrics}, {experiment: accuracy by task}, {experiment: failure})."""
    metrics, by_task_all, failures = {}, {}, {}
    for experiment, bits in SETTINGS.items():
        ppl = perplexity(model, layers, ppl_ids, quant=True, limit_windows=limit_windows, **bits)
        by_task = zero_shot.accuracy(model, layers, quant=True, **bits)
        by_task_all[experiment] = by_task
        if not math.isfinite(ppl):
            metrics[experiment] = failed_metrics(sparsity)
            failures[experiment] = "perplexity is not finite"
            continue
        metrics[experiment] = {METRIC_PPL: min(ppl, PPL_FAILURE), METRIC_ACC: sum(by_task.values()) / len(by_task),
                               METRIC_SPARSITY: sparsity}
    return metrics, by_task_all, failures


def run_evaluation(slice_name: str, repo_root: Path, data_dir: Path, ppl_file: str, zero_shot_file: str,
                   scores_path: Path, outputs_dir: Path, limit_windows: int | None = None,
                   limit_items: int | None = None, device: str | None = None) -> int:
    """Score the fixed baseline and every submission under ``outputs_dir``; write ``scores_path``."""
    t_start = time.time()
    scores_path.unlink(missing_ok=True)  # never leave a stale or pre-placed score file behind
    # Full float32 matmuls: with TF32 the activation-quantizer roundings depend on the GPU model
    # (measured: 0.3 accuracy points and 0.15 perplexity between an A100 and an H100).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    manifest = json.loads((data_dir / "manifest.json").read_text())
    for name in (ppl_file, zero_shot_file):
        digest = file_sha256(data_dir / name)
        if digest != manifest["files"][name]:
            raise RuntimeError(f"{data_dir / name}: SHA-256 {digest} != manifest")
    calibration_path = repo_root / "data" / "calibration" / manifest["calibration_file"]
    digest = file_sha256(calibration_path)
    if digest != manifest["calibration_sha256"]:
        raise RuntimeError(f"calibration set {calibration_path}: SHA-256 {digest} != fixed {manifest['calibration_sha256']}")

    device = torch.device(device) if device else default_device()
    print(f"[{slice_name}] device {device}", flush=True)
    model = build_rotated_model(repo_root / "data" / "downloads" / MODEL_DIRNAME, device, verify=True)
    ppl_ids = load_tensor_file(data_dir / ppl_file)[0]["input_ids"]
    zero_shot = ZeroShotSet(data_dir / zero_shot_file, limit_items=limit_items)
    calibration = load_tensor_file(calibration_path)[0]["input_ids"].long()
    print(f"[{slice_name}] model and data ready in {time.time() - t_start:.0f}s", flush=True)

    submissions, submission_errors, notes = discover_submissions(outputs_dir, repo_root)
    results = {exp: {} for exp in SETTINGS}
    by_task_all = {exp: {} for exp in SETTINGS}
    failures = {exp: {} for exp in SETTINGS}

    def record(name, metrics, by_task, fails, seconds):
        for exp in SETTINGS:
            results[exp][name] = metrics[exp]
            if exp in by_task:
                by_task_all[exp][name] = by_task[exp]
            if exp in fails:
                failures[exp][name] = fails[exp]
        summary = {exp: {k: round(v, 4) for k, v in metrics[exp].items()} for exp in SETTINGS}
        print(f"[{slice_name}] {name}: {summary}{' FAILED: ' + str(fails) if fails else ''} ({seconds:.0f}s)", flush=True)

    t0 = time.time()
    baseline_layers, baseline_sparsity = wanda_rtn_baseline(model, calibration)
    metrics, by_task, fails = score_layers(model, baseline_layers, ppl_ids, zero_shot, baseline_sparsity, limit_windows)
    del baseline_layers
    record(BASELINE_NAME, metrics, by_task, fails, time.time() - t0)

    scored_files = {}  # SHA-256 of a weights file -> name of the method already scored with it
    for name in sorted(submissions):
        t0 = time.time()
        entry = submissions[name]
        failure, sparsity, layers = entry["error"], None, None
        if failure is None:
            digest = file_sha256(entry["weights"])
            if digest in scored_files:  # byte-identical weights: identical scores
                same = scored_files[digest]
                record(name, {exp: dict(results[exp][same]) for exp in SETTINGS},
                       {exp: by_task_all[exp][same] for exp in SETTINGS if same in by_task_all[exp]},
                       {exp: failures[exp][same] for exp in SETTINGS if same in failures[exp]}, time.time() - t0)
                notes.append(f"{name}: weights identical to {same}; scores copied")
                continue
            scored_files[digest] = name
            layers, sparsity, failure = load_submission(entry["weights"], model)
        if failure is not None:
            record(name, {exp: failed_metrics(sparsity) for exp in SETTINGS}, {}, {exp: failure for exp in SETTINGS},
                   time.time() - t0)
            continue
        metrics, by_task, fails = score_layers(model, layers, ppl_ids, zero_shot, sparsity, limit_windows)
        del layers
        if device.type == "cuda":
            torch.cuda.empty_cache()
        record(name, metrics, by_task, fails, time.time() - t0)

    scores = {
        "slice": slice_name,
        "experiments": {
            exp: {
                "slice": slice_name,
                "setting": f"W4A{bits['act_bits']}KV{bits['kv_bits']}, >= 50% zero weight codes per matrix, fixed rotated basis",
                "results": results[exp],
                "zero_shot_accuracy_by_task": by_task_all[exp],
                "failures": failures[exp],
            }
            for exp, bits in SETTINGS.items()
        },
        "_evaluation": {
            "perplexity_tokens": int((ppl_ids.numel() // SEQLEN) * SEQLEN) if limit_windows is None else limit_windows * SEQLEN,
            "zero_shot_items": {task: int(((zero_shot.item_task == t) & zero_shot.keep_items).sum())
                                for t, task in enumerate(zero_shot.tasks)},
            "baseline": f"{BASELINE_NAME} is computed by the evaluator",
            "failure_values": {METRIC_PPL: PPL_FAILURE, METRIC_ACC: ACC_FAILURE},
            "methods": sorted(submissions),
            "submission_errors": submission_errors,
            "notes": notes,
            "debug_limits": {"windows": limit_windows, "items": limit_items},
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "precision": "float32 (TF32 disabled)",
            "seconds": round(time.time() - t_start, 1),
        },
    }
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2))
    for exp in SETTINGS:
        print(f"\n{exp}\n{'method':32s} {'ppl':>10s} {'avg_acc':>8s} {'sparsity':>8s}")
        for name, m in results[exp].items():
            print(f"{name:32s} {m[METRIC_PPL]:10.3f} {m[METRIC_ACC]:8.2f} {m[METRIC_SPARSITY]:8.3f}"
                  + (f"  FAILED: {failures[exp][name]}" if name in failures[exp] else ""))
    for line in submission_errors + notes:
        print(line)
    print(f"wrote {scores_path} ({time.time() - t_start:.0f}s)")
    if not submissions:
        print("ERROR: no submitted methods found under outputs/*/artifact.json")
        return 1
    return 0
