"""Positional encoding modules: NoPE, Learned Absolute PE, Relative Position Bias, RoPE, and ALiBi."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


class LearnedAbsolutePE(nn.Module):
    """Standard GPT-2 style learned absolute positional embeddings."""

    def __init__(self, max_seq_len: int, d_model: int, init_std: float = 0.02):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.weight = nn.Embedding(max_seq_len, d_model)
        nn.init.normal_(self.weight.weight, mean=0.0, std=init_std)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len={self.max_seq_len} for LearnedAbsolutePE."
            )
        pos_ids = torch.arange(seq_len, dtype=torch.long, device=device)
        return self.weight(pos_ids).unsqueeze(0)  # [1, T, d_model]


class RelativePositionBias(nn.Module):
    """Learned causal relative positional bias (T5 / Shaw-style scalar per-head bias).

    For every causal query-key pair ``(t, s)`` with ``s <= t``, looks up a learned
    per-head scalar bias indexed by the clamped relative distance
    ``d = min(t - s, max_distance)``. Future positions ``(s > t)`` receive ``-inf``.
    """

    def __init__(self, n_heads: int, max_distance: int = 32):
        super().__init__()
        if max_distance < 1:
            raise ValueError(f"max_distance must be >= 1, got {max_distance}.")
        self.n_heads = n_heads
        self.max_distance = max_distance
        # Distances 0, 1, ..., max_distance -> (max_distance + 1) learned buckets per head
        self.bias_table = nn.Embedding(max_distance + 1, n_heads)
        nn.init.zeros_(self.bias_table.weight)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return causal additive attention bias of shape ``[1, n_heads, T, T]``."""
        pos = torch.arange(seq_len, device=device)
        # dist[t, s] = t - s >= 0 for causal positions s <= t
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)  # [T, T]
        clamped = dist.clamp(min=0, max=self.max_distance)
        bias = self.bias_table(clamped)  # [T, T, n_heads]
        bias = bias.permute(2, 0, 1).unsqueeze(0)  # [1, n_heads, T, T]

        future_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1
        )
        bias = bias.masked_fill(future_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        return bias.to(dtype=dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE; Su et al., 2021).

    Applies 2D rotations to pairs of coordinates in query and key vectors so their
    dot product depends only on relative token distance ``(t - s)``.
    """

    def __init__(self, head_dim: int, max_seq_len: int = 512, theta: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head_dim, got {head_dim}.")
        self.head_dim = head_dim
        self.theta = theta

        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_seq_len = 0
        self.register_buffer("_cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("_sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))  # [T, head_dim // 2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [T, head_dim]
        self._cos_cached = emb.cos()[None, None, :, :]  # [1, 1, T, head_dim]
        self._sin_cached = emb.sin()[None, None, :, :]  # [1, 1, T, head_dim]
        self._cached_seq_len = seq_len

    def get_cos_sin(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self._cached_seq_len or self._cos_cached.device != device:
            self._build_cache(max(seq_len, self._cached_seq_len), device=device)
        return (
            self._cos_cached[:, :, :seq_len, :].to(dtype=dtype),
            self._sin_cached[:, :, :seq_len, :].to(dtype=dtype),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate query ``[B, H_q, T, D]`` and key ``[B, H_kv, T, D]`` tensors."""
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class ALiBiBias(nn.Module):
    """Attention with Linear Biases (ALiBi; Press et al., 2022).

    Adds a non-learned, head-specific linear penalty ``-m_h * (t - s)`` directly
    to causal attention scores before softmax (and ``-inf`` for future tokens).
    """

    def __init__(self, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        slopes = self._compute_slopes(n_heads)
        self.register_buffer("slopes", slopes.view(1, n_heads, 1, 1), persistent=False)

    @staticmethod
    def _compute_slopes(n_heads: int) -> torch.Tensor:
        def _power_of_2_slopes(n: int) -> list[float]:
            start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3.0)))
            ratio = start
            return [start * (ratio ** i) for i in range(n)]

        if math.log2(n_heads).is_integer():
            slopes = _power_of_2_slopes(n_heads)
        else:
            closest_pow2 = 2 ** math.floor(math.log2(n_heads))
            slopes = _power_of_2_slopes(closest_pow2)
            extra = _power_of_2_slopes(2 * closest_pow2)[0::2]
            slopes.extend(extra[: n_heads - closest_pow2])
        return torch.tensor(slopes, dtype=torch.float32)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return causal additive attention bias of shape ``[1, n_heads, T, T]``."""
        pos = torch.arange(seq_len, device=device)
        # rel[t, s] = s - t <= 0 for causal positions s <= t
        rel = pos.unsqueeze(0) - pos.unsqueeze(1)  # [T, T]
        bias = self.slopes.to(device=device, dtype=torch.float32) * rel.unsqueeze(0).unsqueeze(0)
        future_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1
        )
        bias = bias.masked_fill(future_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        return bias.to(dtype=dtype)
