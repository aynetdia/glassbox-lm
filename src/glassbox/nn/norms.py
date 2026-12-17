"""Normalization layers (LayerNorm and RMSNorm) with a unified factory."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import NormKind


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    Normalizes activations by their RMS magnitude without mean-centering or bias:
        RMSNorm(x) = gamma * x / sqrt(mean(x^2) + eps)

    Computes the variance in FP32 for numerical stability under mixed precision.
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        inv_rms = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_float * inv_rms).to(dtype=x.dtype)
        return out * self.weight


def build_norm(kind: NormKind, d_model: int, eps: float = 1e-6) -> nn.Module:
    """Instantiate a normalization layer by name."""
    if kind == "rmsnorm":
        return RMSNorm(d_model, eps=eps)
    if kind == "layernorm":
        return nn.LayerNorm(d_model, eps=eps)
    raise ValueError(f"Unknown norm kind: {kind!r}. Expected 'rmsnorm' or 'layernorm'.")
