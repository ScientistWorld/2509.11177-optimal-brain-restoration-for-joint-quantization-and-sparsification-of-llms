"""Core Optimal Brain Restoration operators.

This module implements the paper's row-wise Hessian approximation and group
error compensation. It is intentionally independent from Hugging Face model
code so the same compression step can be applied to full LLM layers or to the
scaled layer-reconstruction benchmark used in this workspace.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class QuantizationResult:
    dequantized: torch.Tensor
    integer: torch.Tensor
    scale: torch.Tensor


def symmetric_row_quantize(weight: torch.Tensor, bits: int = 4) -> QuantizationResult:
    """Symmetric per-row RTN quantization followed by dequantization."""
    if bits < 2:
        raise ValueError("bits must be >= 2 for signed symmetric quantization")
    maxq = float(2 ** (bits - 1) - 1)
    scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / maxq
    q = torch.clamp(torch.round(weight / scale), -maxq - 1, maxq)
    return QuantizationResult(dequantized=q * scale, integer=q.to(torch.int8), scale=scale)


def wanda_mask(
    weight: torch.Tensor,
    calibration_x: torch.Tensor,
    sparsity: float = 0.5,
    prune_n: int = 0,
    prune_m: int = 0,
) -> torch.Tensor:
    """Return a 1=retain, 0=prune WANDA mask."""
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")
    activation_scale = torch.sqrt(torch.mean(calibration_x.float().pow(2), dim=0).clamp_min(1e-12))
    metric = weight.abs() * activation_scale.reshape(1, -1)
    mask = torch.ones_like(weight, dtype=torch.bool)
    if prune_n:
        if prune_m <= 0 or weight.shape[1] % prune_m != 0:
            raise ValueError("n:m pruning requires prune_m > 0 and divisible columns")
        for start in range(0, weight.shape[1], prune_m):
            block = metric[:, start : start + prune_m]
            prune_idx = torch.topk(block, prune_n, dim=1, largest=False).indices + start
            mask.scatter_(1, prune_idx, False)
    else:
        prune_count = int(weight.shape[1] * sparsity)
        if prune_count:
            prune_idx = torch.topk(metric, prune_count, dim=1, largest=False).indices
            mask.scatter_(1, prune_idx, False)
    return mask


def hessian_from_activations(calibration_x: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    """Empirical Fisher/Hessian approximation H = 2 X^T X with damping."""
    x = calibration_x.float()
    hessian = 2.0 * (x.T @ x) / max(1, x.shape[0])
    diag_mean = torch.diag(hessian).mean().clamp_min(1e-8)
    hessian = hessian + damp * diag_mean * torch.eye(hessian.shape[0], dtype=hessian.dtype)
    return hessian


def naive_joint_compress(
    weight: torch.Tensor,
    calibration_x: torch.Tensor,
    bits: int = 4,
    sparsity: float = 0.5,
    prune_n: int = 0,
    prune_m: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """WANDA prune then RTN quantize without OBR compensation."""
    mask = wanda_mask(weight.float(), calibration_x.float(), sparsity=sparsity, prune_n=prune_n, prune_m=prune_m)
    compressed = symmetric_row_quantize(weight.float() * mask.float(), bits=bits).dequantized
    return compressed, mask


def obr_rtn_compress(
    weight: torch.Tensor,
    calibration_x: torch.Tensor,
    bits: int = 4,
    sparsity: float = 0.5,
    alpha: float = 0.5,
    damp: float = 0.01,
    prune_n: int = 0,
    prune_m: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply OBR pruning and quantization compensation, then RTN quantize.

    The input weight is expected to be the paper's rotated weight matrix. The
    benchmark wrapper applies a deterministic Hadamard-style orthogonal
    preprocessing before calling this routine.

    The sign follows the official OBR release
    (QuaRot/obr_utils.py::optimal_brain_restoration). Its pseudocode in the
    paper writes a negative sign because it names the lost information w_E as
    the pruning error; the actual perturbation of pruned entries is -w_E, so the
    loss-minimizing retained update is H_RR^{-1} H_RE w_E.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    w = weight.float()
    hessian = hessian_from_activations(calibration_x, damp=damp)
    mask = wanda_mask(w, calibration_x.float(), sparsity=sparsity, prune_n=prune_n, prune_m=prune_m)
    pruned = w * mask.float()
    delta = torch.zeros_like(w)

    for row in range(w.shape[0]):
        retain = torch.nonzero(mask[row], as_tuple=False).flatten()
        evict = torch.nonzero(~mask[row], as_tuple=False).flatten()
        if retain.numel() == 0 or evict.numel() == 0:
            continue

        h_rr = hessian[retain][:, retain]
        h_re = hessian[retain][:, evict]
        rhs = h_re @ w[row, evict]
        delta_prune = torch.linalg.solve(h_rr, rhs)
        compensated_retain = pruned[row, retain] + delta_prune

        quantized_retain = symmetric_row_quantize(compensated_retain.unsqueeze(0), bits=bits).dequantized.squeeze(0)
        q_error = compensated_retain - quantized_retain

        split = int(alpha * retain.numel())
        split = min(max(split, 1), retain.numel() - 1)
        e2_pos = torch.arange(0, split)
        r2_pos = torch.arange(split, retain.numel())
        h_r2e2 = h_rr[r2_pos][:, e2_pos]
        h_r2r2 = h_rr[r2_pos][:, r2_pos]
        rhs2 = h_r2e2 @ q_error[e2_pos]
        delta_quant = torch.linalg.solve(h_r2r2, rhs2)
        delta_prune[r2_pos] += delta_quant
        delta[row, retain] = delta_prune

    compensated = pruned + delta
    compressed = symmetric_row_quantize(compensated, bits=bits).dequantized
    compressed = compressed * mask.float()
    return compressed, mask, delta


def layer_metrics(
    original: torch.Tensor,
    compressed: torch.Tensor,
    calibration_x: torch.Tensor,
    test_x: torch.Tensor,
    mask: torch.Tensor,
    bits: int,
) -> dict[str, float]:
    """Compute method-agnostic layer reconstruction and compression metrics."""
    original = original.float()
    compressed = compressed.float()
    test_x = test_x.float()
    diff = compressed - original
    y = test_x @ original.T
    y_diff = test_x @ diff.T
    denom = torch.mean(y.pow(2)).clamp_min(1e-12)
    rel_mse = torch.mean(y_diff.pow(2)) / denom
    hessian = hessian_from_activations(calibration_x)
    h_loss = torch.einsum("oi,ij,oj->", diff, hessian, diff) / original.shape[0]
    return {
        "relative_output_mse": float(rel_mse.item()),
        "hessian_objective": float(h_loss.item()),
        "sparsity_pct": float((~mask).float().mean().item() * 100.0),
        "weight_bits": float(bits),
        "compression_factor": float(16.0 / (bits * (1.0 - (~mask).float().mean().item()))),
    }
