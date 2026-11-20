"""Optimal Brain Restoration (OBR) for joint 4-bit quantization and 50% sparsity.

Implements the paper's per-layer procedure (Sec. 4, Algorithm 1), following the
official release (QuaRot/obr_utils.py, ``OBR_Wrapper.optimal_brain_restoration``):

1. Hessian ``H = 2 E[x x^T]`` of the layer input (Eq. 5, row-wise decoupled,
   Eq. 6), damped by 1% of its mean diagonal.
2. Per-row symmetric INT4 quantizer fitted on the *dense* rotated weight
   (MSE-optimal clipping, the QuaRot ``w_clip`` default).
3. WANDA mask: per row, prune the 50% smallest ``|W_ij| * ||x_j||``.
4. OBR for pruning (Eq. 9): for every row, the retained set R1 absorbs the
   pruned weights' contribution, ``dw_R1 = H_R1R1^{-1} H_R1E1 w_E1``.
5. OBR for quantization (Eq. 10): retained columns with index < alpha * C_in
   form the eviction set E2, the rest R2; the round-to-nearest error of E2 is
   moved onto R2, ``dw_R2 = H_R2R2^{-1} H_R2E2 e_E2``.
6. Final round-to-nearest with the step-2 quantizer (OBR_RTN), or GPTQ on the
   columns >= alpha * C_in (OBR_GPTQ).

Sign convention: the paper writes ``-H^{-1} H e`` with e the lost information;
the perturbation of the evicted entries is ``-w_E`` (pruning) and
``q - w`` (quantization), so the loss-minimising update of the retained
entries is ``+H_RR^{-1} H_RE w_E`` and ``+H^{-1} H (w - q)``, as in the
official code.

All rows of a matrix are solved in batches on the GPU. Retained indices are
ordered by decreasing column index, so R2 is a leading block of R1 and its
Cholesky factor is the leading block of R1's factor: one factorisation per row
serves both solves (mathematically identical to two separate solves).

Also provided: the paper's SparseGPT+GPTQ joint baseline
(``baseline_with_sparsegpt_gptq_obs``) and the uncompensated WANDA+RTN baseline.
"""

from __future__ import annotations

import torch

CODE_MIN, CODE_MAX = -8, 7


# ── Quantizer and mask ──────────────────────────────────────────────────────


def mse_clip_scale(weight: torch.Tensor, maxq: int = CODE_MAX, norm: float = 2.4, grid: int = 100,
                   maxshrink: float = 0.8) -> torch.Tensor:
    """GPTQ/QuaRot WeightQuantizer(perchannel=True, sym=True, mse=True).find_params."""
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


def fp16_scale(scale: torch.Tensor) -> torch.Tensor:
    """Scales are stored in float16; quantize against exactly the stored value."""
    return scale.half().float()


def rtn_codes(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.round(weight / scale.view(-1, 1)), CODE_MIN, CODE_MAX)


def wanda_mask(weight: torch.Tensor, mean_square: torch.Tensor, sparsity: float = 0.5) -> torch.Tensor:
    """True = keep. WANDA: prune the int(C_in * sparsity) smallest |W_ij| * ||x_j|| per row."""
    metric = weight.abs() * torch.sqrt(mean_square.clamp_min(0)).view(1, -1)
    prune = torch.sort(metric, dim=1, stable=True).indices[:, : int(weight.shape[1] * sparsity)]
    mask = torch.ones_like(weight, dtype=torch.bool)
    mask.scatter_(1, prune, False)
    return mask


def damped(hessian: torch.Tensor, percdamp: float) -> torch.Tensor:
    out = hessian.clone()
    out.diagonal().add_(percdamp * torch.mean(torch.diag(hessian)))
    return out


def upper_cholesky_inverse(hd: torch.Tensor) -> torch.Tensor:
    """GPTQ's Hinv: upper Cholesky factor of H^{-1}."""
    return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(hd)), upper=True)


# ── OBR compensation ────────────────────────────────────────────────────────


ROW_BATCH_BYTES = 4e9  # fixed, so results never depend on free memory (batch size changes float rounding)


def _row_batch(m: int) -> int:
    return max(1, int(ROW_BATCH_BYTES // (6 * m * m * 4)))


@torch.no_grad()
def obr_compensate(weight: torch.Tensor, hd: torch.Tensor, mask: torch.Tensor, scale: torch.Tensor,
                   alpha: float = 0.5, quant_compensation: bool = True) -> torch.Tensor:
    """Return W_bar + Delta^OBR (Algorithm 1, step 2) for every row.

    ``hd``: damped Hessian; ``mask``: True = retained; ``scale``: per-row
    quantizer step used for the quantization error of the eviction set.
    """
    rows, cols = weight.shape
    device = weight.device
    split = int(cols * alpha)
    col_index = torch.arange(cols, device=device).expand(rows, cols)
    # Retained columns in decreasing order (R2 = columns >= split come first), -1 = padding.
    keyed = torch.where(mask, col_index, torch.full_like(col_index, -1))
    m = int(mask.sum(1).max())
    order = torch.sort(keyed, dim=1, descending=True).values[:, :m]
    # One spare column absorbs the padding entries, so every real column is written exactly once (deterministic).
    out = torch.cat([weight * mask, torch.zeros(rows, 1, device=device, dtype=weight.dtype)], 1)
    batch = _row_batch(m)
    eye_m = torch.eye(m, device=device, dtype=torch.float32)
    for r0 in range(0, rows, batch):
        r1 = min(rows, r0 + batch)
        idx = order[r0:r1]
        valid = idx >= 0
        idxc = idx.clamp_min(0)
        w = weight[r0:r1]
        # b1 = H_{R1,E1} w_{E1}
        b1 = torch.gather((w * ~mask[r0:r1]) @ hd, 1, idxc) * valid
        h_sub = hd[idxc.unsqueeze(2), idxc.unsqueeze(1)]
        pair_valid = valid.unsqueeze(2) & valid.unsqueeze(1)
        h_sub = torch.where(pair_valid, h_sub, eye_m)
        chol, info = torch.linalg.cholesky_ex(h_sub)
        if bool((info != 0).any()):
            chol = torch.linalg.cholesky(h_sub.double()).float()
        delta = torch.cholesky_solve(b1.unsqueeze(2), chol).squeeze(2) * valid
        if quant_compensation:
            s = scale[r0:r1].view(-1, 1)
            w_prime = torch.gather(w, 1, idxc) * valid + delta
            error = w_prime - torch.clamp(torch.round(w_prime / s), CODE_MIN, CODE_MAX) * s
            evict = valid & (idx < split)  # E2
            retain = valid & (idx >= split)  # R2, the leading block
            b2 = torch.bmm(h_sub, (error * evict).unsqueeze(2)).squeeze(2) * retain
            pair_retain = retain.unsqueeze(2) & retain.unsqueeze(1)
            chol2 = torch.where(pair_retain, chol, eye_m)
            delta = delta + torch.cholesky_solve(b2.unsqueeze(2), chol2).squeeze(2) * retain
            del chol2, pair_retain
        target = torch.where(valid, idxc, torch.full_like(idxc, cols))
        updated = torch.gather(out[r0:r1], 1, target) + delta * valid
        out[r0:r1] = out[r0:r1].scatter(1, target, updated)
        del h_sub, chol, pair_valid
    return out[:, :cols].contiguous()


@torch.no_grad()
def gptq_tail_codes(weight: torch.Tensor, hd: torch.Tensor, mask: torch.Tensor, scale: torch.Tensor,
                    start: int, blocksize: int = 128) -> torch.Tensor:
    """GPTQ over columns >= start, keeping masked entries at zero (official obr_gptq_quantization)."""
    w = weight.clone()
    hinv = upper_cholesky_inverse(hd)
    s = scale.view(-1)
    codes = torch.zeros_like(w)
    cols = w.shape[1]
    for i1 in range(start, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        w1 = w[:, i1:i2].clone()
        err1 = torch.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = w1[:, i]
            code = torch.clamp(torch.round(col / s), CODE_MIN, CODE_MAX) * mask[:, i1 + i]
            codes[:, i1 + i] = code
            err = (col - code * s) / hinv1[i, i]
            w1[:, i:] -= err.unsqueeze(1) @ hinv1[i, i:].unsqueeze(0)
            err1[:, i] = err
        w[:, i2:] -= err1 @ hinv[i1:i2, i2:]
    return codes


@torch.no_grad()
def sparsegpt_gptq_codes(weight: torch.Tensor, hd: torch.Tensor, scale: torch.Tensor, sparsity: float = 0.5,
                         blocksize: int = 128) -> torch.Tensor:
    """SparseGPT with joint GPTQ quantization (official baseline_with_sparsegpt_gptq_obs)."""
    w = weight.clone()
    hinv = upper_cholesky_inverse(hd)
    s = scale.view(-1)
    codes = torch.zeros_like(w)
    cols = w.shape[1]
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        w1 = w[:, i1:i2].clone()
        err1 = torch.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]
        tmp = w1**2 / torch.diag(hinv1).view(1, -1) ** 2
        thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
        prune1 = tmp <= thresh
        for i in range(i2 - i1):
            col = w1[:, i]
            q = col.clone()
            q[prune1[:, i]] = 0
            code = torch.clamp(torch.round(q / s), CODE_MIN, CODE_MAX)
            codes[:, i1 + i] = code
            err = (col - code * s) / hinv1[i, i]
            w1[:, i:] -= err.unsqueeze(1) @ hinv1[i, i:].unsqueeze(0)
            err1[:, i] = err
        w[:, i2:] -= err1 @ hinv[i1:i2, i2:]
    return codes


# ── Per-matrix entry point ──────────────────────────────────────────────────

MODES = ("obr_rtn", "obr_gptq", "obr_prune_only", "sparsegpt_gptq", "wanda_rtn")


@torch.no_grad()
def compress_matrix(weight: torch.Tensor, second_moment: torch.Tensor, mode: str = "obr_rtn", alpha: float = 0.5,
                    percdamp: float = 0.01, sparsity: float = 0.5, blocksize: int = 128
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress one rotated weight (C_out x C_in) given E[x x^T] of its input.

    Returns (int8 codes in [-8, 7], float16 per-row scales).
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}")
    w = weight.float().clone()
    hessian = 2.0 * second_moment.float()
    if mode == "wanda_rtn":
        pruned = w * wanda_mask(w, torch.diag(second_moment), sparsity)
        scale = fp16_scale(mse_clip_scale(pruned))
        return rtn_codes(pruned, scale).to(torch.int8), scale.half()
    scale = fp16_scale(mse_clip_scale(w))  # quantizer fitted on the dense weight (official find_params(W))
    dead = torch.diag(hessian) == 0
    hessian[dead, dead] = 1.0
    w[:, dead] = 0.0
    hd = damped(hessian, percdamp)
    if mode == "sparsegpt_gptq":
        return sparsegpt_gptq_codes(w, hd, scale, sparsity, blocksize).to(torch.int8), scale.half()
    mask = wanda_mask(w, torch.diag(second_moment), sparsity)
    compensated = obr_compensate(w, hd, mask, scale, alpha, quant_compensation=(mode != "obr_prune_only"))
    if mode == "obr_gptq":
        split = int(alpha * w.shape[1])
        codes = torch.zeros_like(w)
        codes[:, :split] = rtn_codes(compensated[:, :split], scale)
        codes[:, split:] = gptq_tail_codes(compensated, hd, mask, scale, split, blocksize)[:, split:]
    else:
        codes = rtn_codes(compensated, scale)
    codes = codes * mask
    return codes.to(torch.int8), scale.half()
