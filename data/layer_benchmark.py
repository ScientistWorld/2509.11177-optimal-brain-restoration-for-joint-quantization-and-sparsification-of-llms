"""Shared, method-independent inputs for the scaled layer benchmark."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file


DEFAULT_TENSORS = [
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.self_attn.v_proj.weight",
    "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.up_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
]


def experiment_name(tensor_name: str) -> str:
    return "qwen25_15b_layer_reconstruction_" + tensor_name.split(".")[-2]


def load_weight_slice(model_dir: Path, tensor_name: str, rows: int, cols: int) -> torch.Tensor:
    model_file = model_dir / "model.safetensors"
    if not model_file.exists():
        raise FileNotFoundError(f"Expected single safetensors file at {model_file}")
    tensors = load_file(str(model_file), device="cpu")
    if tensor_name not in tensors:
        raise KeyError(f"{tensor_name} not found in {model_file}")
    return tensors[tensor_name].float()[:rows, :cols].contiguous()


def make_activations(samples: int, cols: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    latent = torch.randn(samples, 32, generator=gen)
    mixer = torch.randn(32, cols, generator=gen) / (32**0.5)
    structured = latent @ mixer
    noise = 0.35 * torch.randn(samples, cols, generator=gen)
    x = structured + noise
    x = x / x.std(dim=0, keepdim=True).clamp_min(1e-6)
    split = samples // 2
    return x[:split].contiguous(), x[split:].contiguous()


def _check_power_of_two(cols: int) -> None:
    if cols <= 0 or (cols & (cols - 1)) != 0:
        raise ValueError(f"Fixed orthogonal preprocessing requires a power-of-two column count, got {cols}")


def _orthogonal_transform_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Apply the benchmark's fixed normalized orthogonal transform."""
    cols = x.shape[-1]
    _check_power_of_two(cols)
    y = x.float().contiguous().view(-1, cols)
    h = 1
    while h < cols:
        y = y.view(-1, cols // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.view(-1, cols)
        h *= 2
    return (y / (cols**0.5)).view_as(x)


def preprocessing_signs(cols: int, seed: int) -> torch.Tensor:
    """Deterministic random sign diagonal for the fixed preprocessing transform."""
    _check_power_of_two(cols)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.randint(0, 2, (cols,), generator=gen, dtype=torch.int8).float()
    return signs.mul_(2.0).sub_(1.0)


def apply_fixed_preprocessing(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Right-multiply a matrix by the benchmark's fixed orthogonal transform."""
    if x.shape[-1] != signs.numel():
        raise ValueError(f"Rotation signs length {signs.numel()} != tensor width {x.shape[-1]}")
    return _orthogonal_transform_last_dim(x.float() * signs.to(dtype=torch.float32, device=x.device))
