"""Flexible MLP / FFN modules: Standard, SwiGLU, TiedSym, Hybrid, and Zero (attn-only).

All modules follow standard PyTorch ``nn.Linear`` conventions (``[d_out, d_in]``)
and expose ``HookPoint``s so mechanistic diagnostics work uniformly across
every MLP variant.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ActivationKind, MLPConfig
from .hooks import HookPoint


def build_activation(kind: ActivationKind) -> nn.Module:
    if kind == "gelu":
        return nn.GELU()
    if kind == "relu":
        return nn.ReLU()
    if kind == "silu":
        return nn.SiLU()
    raise ValueError(f"Unknown activation kind: {kind!r}. Expected 'gelu', 'relu', or 'silu'.")


class ZeroMLP(nn.Module):
    """Additive-identity MLP returning zeros (for attention-only models, e.g. Zhu et al. Sec. 4).

    Inside a residual block ``x_out = x + MLP(Norm(x))``, returning zeros leaves
    the residual stream ``x`` unchanged (whereas returning ``x`` would add an extra
    copy of ``Norm(x)``).
    """

    def __init__(self):
        super().__init__()
        self.hook_out = HookPoint("out")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hook_out(torch.zeros_like(x))


class StandardMLP(nn.Module):
    """Standard 2-layer untied MLP: ``W_down sigma(W_up x)``."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        activation: ActivationKind = "gelu",
        bias: bool = False,
        dropout: float = 0.0,
        total_layers: int = 1,
        init_std: float = 0.02,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w_up = nn.Linear(d_model, d_ff, bias=bias)
        self.w_down = nn.Linear(d_ff, d_model, bias=bias)
        self.act = build_activation(activation)
        self.dropout = nn.Dropout(dropout)

        self.hook_hidden = HookPoint("hidden")
        self.hook_out = HookPoint("out")

        # GPT-2 residual depth scaling on the output projection
        nn.init.normal_(self.w_up.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=init_std / math.sqrt(2.0 * total_layers))
        if bias:
            nn.init.zeros_(self.w_up.bias)
            nn.init.zeros_(self.w_down.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.hook_hidden(self.act(self.w_up(x)))
        out = self.dropout(self.w_down(h))
        return self.hook_out(out)


class SwiGLUMLP(nn.Module):
    """Gated SwiGLU MLP (Shazeer, 2020; LLaMA): ``W_down (SiLU(W_gate x) * W_up x)``."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        bias: bool = False,
        dropout: float = 0.0,
        total_layers: int = 1,
        init_std: float = 0.02,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w_gate = nn.Linear(d_model, d_ff, bias=bias)
        self.w_up = nn.Linear(d_model, d_ff, bias=bias)
        self.w_down = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

        self.hook_hidden = HookPoint("hidden")
        self.hook_out = HookPoint("out")

        nn.init.normal_(self.w_gate.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=init_std / math.sqrt(2.0 * total_layers))
        if bias:
            nn.init.zeros_(self.w_gate.bias)
            nn.init.zeros_(self.w_up.bias)
            nn.init.zeros_(self.w_down.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.hook_hidden(F.silu(self.w_gate(x)) * self.w_up(x))
        out = self.dropout(self.w_down(h))
        return self.hook_out(out)


class TiedSymMLP(nn.Module):
    """Hard-tied auto-associative (Hopfield-like) symmetric MLP: ``W^T sigma(W x)``.

    Every neuron shares a single key/value vector ``w_m`` (row ``m`` of ``weight``).

    Initialization scaling derivation (matching GPT-2's StandardMLP at step 0):
      In an untied MLP, ``std(W_up) * std(W_down) = init_std^2 / sqrt(2 * total_layers)``,
      and output standard deviation scales as ``sqrt(d_ff) * std(W_up) * std(W_down)``.
      In a tied MLP, ``W`` appears twice, so output std scales as ``sqrt(d_ff) * std(W)^2``.
      Equating the two gives::

          std(W) = init_std / (2 * total_layers)^(1/4) * (base_d_ff / d_ff)^(1/4)
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        activation: ActivationKind = "gelu",
        bias: bool = False,
        dropout: float = 0.0,
        total_layers: int = 1,
        init_std: float = 0.02,
        base_d_ff: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.act = build_activation(activation)
        self.dropout = nn.Dropout(dropout)

        # W has shape [d_ff, d_model]: up-proj is F.linear(x, W), down-proj is F.linear(h, W.t())
        self.weight = nn.Parameter(torch.empty(d_ff, d_model))
        if bias:
            self.bias_up = nn.Parameter(torch.zeros(d_ff))
            self.bias_down = nn.Parameter(torch.zeros(d_model))
        else:
            self.register_parameter("bias_up", None)
            self.register_parameter("bias_down", None)

        ref_d_ff = base_d_ff or (4 * d_model)
        width_scale = (ref_d_ff / float(d_ff)) ** 0.25
        w_std = init_std / ((2.0 * total_layers) ** 0.25) * width_scale
        nn.init.normal_(self.weight, mean=0.0, std=w_std)

        self.hook_hidden = HookPoint("hidden")
        self.hook_out = HookPoint("out")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.hook_hidden(self.act(F.linear(x, self.weight, self.bias_up)))
        out = self.dropout(F.linear(h, self.weight.t(), self.bias_down))
        return self.hook_out(out)


class HybridMLP(nn.Module):
    """Parallel symmetric + asymmetric MLP: ``SymMLP(x) + StandardMLP(x)``.

    Splits total hidden width ``d_ff`` into ``d_asym = round(d_ff * asym_width_ratio)``
    and ``d_sym = d_ff - d_asym``. Useful for bottlenecking or penalizing the
    asymmetric branch while leaving the symmetric branch unconstrained.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        asym_width_ratio: float = 0.5,
        activation: ActivationKind = "gelu",
        bias: bool = False,
        dropout: float = 0.0,
        total_layers: int = 1,
        init_std: float = 0.02,
    ):
        super().__init__()
        if not (0.0 < asym_width_ratio < 1.0):
            raise ValueError(f"asym_width_ratio must be in (0, 1), got {asym_width_ratio}.")
        d_asym = max(1, int(round(d_ff * asym_width_ratio)))
        d_sym = max(1, d_ff - d_asym)

        self.sym = TiedSymMLP(
            d_model=d_model,
            d_ff=d_sym,
            activation=activation,
            bias=bias,
            dropout=0.0,
            total_layers=total_layers,
            init_std=init_std,
            base_d_ff=d_ff,
        )
        self.asym = StandardMLP(
            d_model=d_model,
            d_ff=d_asym,
            activation=activation,
            bias=bias,
            dropout=0.0,
            total_layers=total_layers,
            init_std=init_std,
        )
        self.dropout = nn.Dropout(dropout)

        self.hook_sym_out = HookPoint("sym_out")
        self.hook_asym_out = HookPoint("asym_out")
        self.hook_out = HookPoint("out")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s_out = self.hook_sym_out(self.sym(x))
        a_out = self.hook_asym_out(self.asym(x))
        out = self.dropout(s_out + a_out)
        return self.hook_out(out)


def build_mlp(
    d_model: int,
    cfg: MLPConfig,
    total_layers: int = 1,
    init_std: float = 0.02,
) -> nn.Module:
    """Instantiate the configured MLP sublayer."""
    if cfg.kind == "none":
        return ZeroMLP()

    base_d_ff = 4 * d_model
    d_ff = cfg.d_ff if cfg.d_ff is not None else base_d_ff

    if cfg.kind == "standard":
        return StandardMLP(
            d_model=d_model,
            d_ff=d_ff,
            activation=cfg.activation,
            bias=cfg.bias,
            dropout=cfg.dropout,
            total_layers=total_layers,
            init_std=init_std,
        )
    if cfg.kind == "swiglu":
        return SwiGLUMLP(
            d_model=d_model,
            d_ff=d_ff,
            bias=cfg.bias,
            dropout=cfg.dropout,
            total_layers=total_layers,
            init_std=init_std,
        )
    if cfg.kind == "tied":
        tied_d_ff = (2 * d_ff) if (cfg.match_tied_params and cfg.d_ff is None) else d_ff
        return TiedSymMLP(
            d_model=d_model,
            d_ff=tied_d_ff,
            activation=cfg.activation,
            bias=cfg.bias,
            dropout=cfg.dropout,
            total_layers=total_layers,
            init_std=init_std,
            base_d_ff=base_d_ff,
        )
    if cfg.kind == "hybrid":
        return HybridMLP(
            d_model=d_model,
            d_ff=d_ff,
            asym_width_ratio=cfg.asym_width_ratio,
            activation=cfg.activation,
            bias=cfg.bias,
            dropout=cfg.dropout,
            total_layers=total_layers,
            init_std=init_std,
        )
    raise ValueError(f"Unknown MLP kind: {cfg.kind!r}")
