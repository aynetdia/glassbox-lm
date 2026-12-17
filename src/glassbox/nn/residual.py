"""Residual stream wrappers: Standard Pre-LN Residual and Manifold-Constrained Hyper-Connections (mHC).

Standard Residual (single stream, shape ``[B, T, d]``):
    x_{l+1} = x_l + F(Norm(x_l))

mHC (DeepSeek, Xie et al., 2025; ``n`` parallel streams, shape ``[B, T, n, d]``):
    x_{l+1} = H_res @ x_l + H_post^T * F(Norm(H_pre @ x_l))

where:
    - H_pre  = sigmoid(H~_pre)            in (0, 1)^n          (non-negative read)
    - H_post = post_scale * sigmoid(...)  in (0, post_scale)^n (non-negative write)
    - H_res  = SinkhornKnopp(H~_res)      in B_n               (doubly stochastic Birkhoff polytope)

Because H_res is doubly stochastic (all entries >= 0, every row and column sums to 1),
its spectral norm is strictly <= 1 and compositions of H_res remain doubly stochastic,
preserving identity-like signal propagation across arbitrary depth.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn

from ..config import NormKind, ResidualConfig
from .hooks import HookPoint
from .norms import RMSNorm, build_norm


def sinkhorn_knopp(logits: torch.Tensor, iters: int = 20, eps: float = 1e-8) -> torch.Tensor:
    """Project arbitrary square matrices ``[..., n, n]`` onto the Birkhoff polytope.

    Computes ``M = exp(logits)`` (shifted for numerical stability) and alternates
    row and column normalization for ``iters`` steps in FP32.
    """
    orig_dtype = logits.dtype
    shifted = logits.float() - logits.float().amax(dim=(-2, -1), keepdim=True)
    m = torch.exp(shifted)
    for _ in range(iters):
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
    return m.to(dtype=orig_dtype)


class StandardResidual(nn.Module):
    """Standard single-stream Pre-LN residual connection: ``x + F(norm(x))``."""

    def __init__(self, d_model: int, norm_kind: NormKind = "rmsnorm", norm_eps: float = 1e-6):
        super().__init__()
        self.norm = build_norm(norm_kind, d_model, eps=norm_eps)
        self.hook_sublayer_in = HookPoint("sublayer_in")
        self.hook_sublayer_out = HookPoint("sublayer_out")
        self.hook_resid_out = HookPoint("resid_out")

    def forward(
        self,
        x: torch.Tensor,
        sublayer_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        h_in = self.hook_sublayer_in(self.norm(x))
        sub_out = self.hook_sublayer_out(sublayer_fn(h_in))
        return self.hook_resid_out(x + sub_out)


class MHCResidual(nn.Module):
    """Manifold-Constrained Hyper-Connection (mHC) wrapper around a sublayer ``F``.

    Operates on a multi-stream residual tensor ``x`` of shape ``[B, T, n, d]``,
    collapses it via ``H_pre`` into a single ``[B, T, d]`` input for ``F``, and
    blends ``H_res @ x`` with ``H_post^T * F(...)``.

    All routing matrices (``H_pre``, ``H_post``, ``H_res``) pass through dedicated
    ``HookPoint``s so exact Direct Logit Attribution and stream routing plots work
    automatically on mHC models.
    """

    def __init__(
        self,
        d_model: int,
        cfg: ResidualConfig,
        norm_kind: NormKind = "rmsnorm",
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        if cfg.num_streams < 1:
            raise ValueError(f"mHC requires num_streams >= 1, got {cfg.num_streams}.")
        self.d_model = d_model
        self.n_streams = cfg.num_streams
        self.sinkhorn_iters = cfg.sinkhorn_iters
        self.dynamic = cfg.dynamic
        self.post_scale = cfg.post_scale

        self.norm = build_norm(norm_kind, d_model, eps=norm_eps)

        # Static biases initialized near standard single-stream residual behavior:
        # - H_pre  ~ 1/n (uniform average across streams)
        # - H_post ~ 1.0 (when post_scale == 2.0, sigmoid(0) * 2 == 1.0)
        # - H_res  ~ I_n (diagonal bias +4.0 -> Sinkhorn starts close to identity)
        p_init = 1.0 / float(self.n_streams)
        pre_bias_val = math.log(p_init / max(1.0 - p_init, 1e-6)) if self.n_streams > 1 else 0.0
        self.b_pre = nn.Parameter(torch.full((self.n_streams,), pre_bias_val))
        self.b_post = nn.Parameter(torch.zeros(self.n_streams))
        self.b_res = nn.Parameter(torch.eye(self.n_streams) * 4.0)

        if self.dynamic:
            flat_dim = self.n_streams * d_model
            self.dyn_norm = RMSNorm(flat_dim, eps=norm_eps)
            self.phi_pre = nn.Linear(flat_dim, self.n_streams, bias=False)
            self.phi_post = nn.Linear(flat_dim, self.n_streams, bias=False)
            self.phi_res = nn.Linear(flat_dim, self.n_streams * self.n_streams, bias=False)
            nn.init.normal_(self.phi_pre.weight, mean=0.0, std=0.02 / math.sqrt(flat_dim))
            nn.init.normal_(self.phi_post.weight, mean=0.0, std=0.02 / math.sqrt(flat_dim))
            nn.init.normal_(self.phi_res.weight, mean=0.0, std=0.02 / math.sqrt(flat_dim))

            self.alpha_pre = nn.Parameter(torch.tensor(cfg.init_alpha))
            self.alpha_post = nn.Parameter(torch.tensor(cfg.init_alpha))
            self.alpha_res = nn.Parameter(torch.tensor(cfg.init_alpha))

        self.hook_h_pre = HookPoint("h_pre")  # [B, T, n]
        self.hook_h_post = HookPoint("h_post")  # [B, T, n]
        self.hook_h_res = HookPoint("h_res")  # [B, T, n, n]
        self.hook_sublayer_in = HookPoint("sublayer_in")  # [B, T, d]
        self.hook_sublayer_out = HookPoint("sublayer_out")  # [B, T, d]
        self.hook_resid_out = HookPoint("resid_out")  # [B, T, n, d]

    def _compute_mappings(self, x: torch.Tensor):
        bsz, seq_len, n, _ = x.shape
        if self.dynamic:
            x_flat = self.dyn_norm(x.reshape(bsz, seq_len, n * self.d_model))
            tilde_pre = self.alpha_pre * self.phi_pre(x_flat) + self.b_pre
            tilde_post = self.alpha_post * self.phi_post(x_flat) + self.b_post
            tilde_res = (
                self.alpha_res * self.phi_res(x_flat).view(bsz, seq_len, n, n)
                + self.b_res
            )
        else:
            tilde_pre = self.b_pre.view(1, 1, n).expand(bsz, seq_len, n)
            tilde_post = self.b_post.view(1, 1, n).expand(bsz, seq_len, n)
            tilde_res = self.b_res.view(1, 1, n, n).expand(bsz, seq_len, n, n)

        h_pre = self.hook_h_pre(torch.sigmoid(tilde_pre))
        h_post = self.hook_h_post(self.post_scale * torch.sigmoid(tilde_post))
        h_res = self.hook_h_res(sinkhorn_knopp(tilde_res, iters=self.sinkhorn_iters))
        return h_pre, h_post, h_res

    def forward(
        self,
        x: torch.Tensor,
        sublayer_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        h_pre, h_post, h_res = self._compute_mappings(x)

        # Read weighted sum of streams into single [B, T, d] sublayer input:
        # [B, T, n, 1] * [B, T, n, d] -> sum over stream dim 2 -> [B, T, d]
        sub_in = (h_pre.unsqueeze(-1) * x).sum(dim=2)
        sub_in = self.hook_sublayer_in(self.norm(sub_in))

        # Apply core attention or MLP sublayer
        sub_out = self.hook_sublayer_out(sublayer_fn(sub_in))  # [B, T, d]

        # Doubly-stochastic stream mixing: [B, T, n, n] @ [B, T, n, d] -> [B, T, n, d]
        x_res = torch.matmul(h_res, x)
        # Non-negative write back across streams: [B, T, n, 1] * [B, T, 1, d] -> [B, T, n, d]
        x_post = h_post.unsqueeze(-1) * sub_out.unsqueeze(2)
        return self.hook_resid_out(x_res + x_post)
