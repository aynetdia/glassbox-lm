"""Flexible causal self-attention module supporting MHA, MQA, and GQA.

Keeps ``q_proj``, ``k_proj``, ``v_proj``, and ``o_proj`` as separate standard
``nn.Linear`` layers (``[d_out, d_in]``) so optimizers and mechanistic diagnostics
cleanly separate the QK (routing) circuit from the OV (value-output) circuit.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import AttentionConfig
from .hooks import HookPoint
from .pos_encoding import ALiBiBias, RelativePositionBias, RotaryEmbedding, apply_rotary_emb


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads ``[B, H_kv, T, D]`` -> ``[B, H_kv * n_rep, T, D]`` for GQA/MQA."""
    if n_rep == 1:
        return x
    bsz, n_kv_heads, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(bsz, n_kv_heads * n_rep, seq_len, head_dim)
    )


class CausalSelfAttention(nn.Module):
    """Unified Multi-Head (MHA), Multi-Query (MQA), and Grouped-Query (GQA) causal attention.

    Supports:
      - Positional encodings: NoPE, Absolute PE (added at embeddings), Relative Position
        Bias, RoPE, and ALiBi.
      - OV circuit controls: ``standard``, ``frozen`` (freezes V and O), or ``tied``
        (sets ``W_O = W_V^T`` so the effective OV map ``W_O W_V = W_V^T W_V`` is symmetric).
      - Fast path via ``F.scaled_dot_product_attention`` whenever no additive attention
        bias, padding mask, or ``hook_attn_probs`` listener is active.
    """

    def __init__(
        self,
        d_model: int,
        cfg: AttentionConfig,
        total_layers: int = 1,
        init_std: float = 0.02,
    ):
        super().__init__()
        if d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({cfg.n_heads}).")

        self.d_model = d_model
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.resolved_kv_heads()
        self.n_kv_groups = self.n_heads // self.n_kv_heads
        self.head_dim = d_model // self.n_heads
        self.ov_mode = cfg.ov_mode

        if self.ov_mode == "tied":
            if self.n_kv_heads != self.n_heads:
                raise ValueError("ov_mode='tied' requires n_kv_heads == n_heads (MHA).")
            if cfg.bias:
                raise ValueError("ov_mode='tied' requires bias=False so W_O = W_V^T stays symmetric.")

        self.q_proj = nn.Linear(d_model, self.n_heads * self.head_dim, bias=cfg.bias)
        self.k_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=cfg.bias)
        self.v_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=cfg.bias)
        self.o_proj: Optional[nn.Linear] = (
            None if self.ov_mode == "tied" else nn.Linear(d_model, d_model, bias=cfg.bias)
        )

        self.attn_dropout_p = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # HookPoints for zero-overhead tracing and causal interventions
        self.hook_q = HookPoint("q")
        self.hook_k = HookPoint("k")
        self.hook_v = HookPoint("v")
        self.hook_attn_probs = HookPoint("attn_probs")
        self.hook_z = HookPoint("z")  # [B, T, n_heads, head_dim] before o_proj (for per-head DLA)
        self.hook_out = HookPoint("out")  # [B, T, d_model]

        self._init_weights(init_std=init_std, total_layers=total_layers)

        if self.ov_mode == "frozen":
            for p in self.v_proj.parameters():
                p.requires_grad = False
            assert self.o_proj is not None
            for p in self.o_proj.parameters():
                p.requires_grad = False

    def _init_weights(self, init_std: float, total_layers: int) -> None:
        """Initialize projections with GPT-2 residual depth scaling ``1 / sqrt(2 * total_layers)``."""
        nn.init.normal_(self.q_proj.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.k_proj.weight, mean=0.0, std=init_std)
        if self.ov_mode == "tied":
            # W_O W_V = W_V^T W_V scales quadratically with std(W_V), so match
            # std(W_V) * std(W_O) = init_std^2 / sqrt(2 * total_layers) via the 4th root.
            v_std = init_std / ((2.0 * total_layers) ** 0.25)
            nn.init.normal_(self.v_proj.weight, mean=0.0, std=v_std)
        else:
            nn.init.normal_(self.v_proj.weight, mean=0.0, std=init_std)
            assert self.o_proj is not None
            nn.init.normal_(self.o_proj.weight, mean=0.0, std=init_std / math.sqrt(2.0 * total_layers))

        for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            if proj is not None and proj.bias is not None:
                nn.init.zeros_(proj.bias)

    def _needs_eager_attention(
        self,
        score_bias: Optional[nn.Module],
        attn_mask: Optional[torch.Tensor],
    ) -> bool:
        """Return True when we must materialize the explicit ``[B, H, T, T]`` attention matrix.

        PyTorch's fused SDPA kernel is faster during training, but does not expose
        attention probabilities to Python hooks or custom per-head additive biases.
        """
        return (
            score_bias is not None
            or attn_mask is not None
            or len(self.hook_attn_probs._forward_hooks) > 0
        )

    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[RotaryEmbedding] = None,
        score_bias: Optional[ALiBiBias | RelativePositionBias] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if rope is not None:
            cos, sin = rope.get_cos_sin(seq_len, device=x.device, dtype=q.dtype)
            q, k = apply_rotary_emb(q, k, cos, sin)

        q = self.hook_q(q)
        k = self.hook_k(k)
        v = self.hook_v(v)

        k_exp = _repeat_kv(k, self.n_kv_groups)
        v_exp = _repeat_kv(v, self.n_kv_groups)

        drop_p = self.attn_dropout_p if self.training else 0.0
        if not self._needs_eager_attention(score_bias, attn_mask):
            ctx = F.scaled_dot_product_attention(
                q, k_exp, v_exp, dropout_p=drop_p, is_causal=True
            )  # [B, H, T, D]
        else:
            scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if score_bias is not None:
                # ALiBiBias and RelativePositionBias both include the causal -inf mask
                scores = scores + score_bias(seq_len, device=x.device, dtype=scores.dtype)
            else:
                causal_mask = torch.triu(
                    torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1
                )
                scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            if attn_mask is not None:
                # attn_mask: [B, T] with 1 for valid tokens, 0 for padding
                pad_mask = (attn_mask == 0)[:, None, None, :]
                scores = scores.masked_fill(pad_mask, float("-inf"))
            probs = F.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
            probs = self.hook_attn_probs(probs)
            if drop_p > 0.0:
                probs = F.dropout(probs, p=drop_p, training=True)
            ctx = torch.matmul(probs, v_exp)

        z = ctx.transpose(1, 2).contiguous()  # [B, T, H, D]
        z = self.hook_z(z)
        z_flat = z.view(bsz, seq_len, self.d_model)

        if self.ov_mode == "tied":
            out = F.linear(z_flat, self.v_proj.weight.t())
        else:
            assert self.o_proj is not None
            out = self.o_proj(z_flat)

        out = self.resid_dropout(out)
        return self.hook_out(out)


def build_attention(
    d_model: int,
    cfg: AttentionConfig,
    total_layers: int = 1,
    init_std: float = 0.02,
) -> CausalSelfAttention:
    """Instantiate the configured causal self-attention module."""
    if cfg.kind in ("mha", "mqa", "gqa"):
        return CausalSelfAttention(
            d_model=d_model, cfg=cfg, total_layers=total_layers, init_std=init_std
        )
    raise ValueError(f"Unknown attention kind: {cfg.kind!r}")
