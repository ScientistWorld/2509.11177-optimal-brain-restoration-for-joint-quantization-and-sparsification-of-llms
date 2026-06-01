"""Shared, method-independent inputs for the scaled OBR layer benchmark."""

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
