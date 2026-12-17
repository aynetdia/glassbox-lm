"""Optimizer factory & semantic parameter-role routing for SGD, AdamW, Muon, and EPFL Scion.

Uses ``model.parameter_roles()`` rather than brittle parameter-name regexes so
weight decay, spectral radii, and optimizer selection stay decoupled from layer
naming conventions.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import torch
from torch.optim import AdamW, Optimizer, SGD

from ..config import OptimConfig
from ..nn import CausalLM

# Roles that are never sent to 2D spectral matrix optimizers (Muon / Scion Spectral)
_EMBED_ROLES = {"embed", "pos_embed", "lm_head"}
_NO_DECAY_ROLES = {"norm_1d"}


class MultiOptimizer:
    """Thin wrapper combining multiple PyTorch optimizers (e.g., Muon/Scion + aux AdamW).

    Exposes the standard optimizer interface (``zero_grad``, ``step``, ``state_dict``,
    ``load_state_dict``, ``param_groups``) so the training loop treats single and
    composite optimizers identically.
    """

    def __init__(self, optimizers: Dict[str, Optimizer], summary_info: Dict[str, Any]):
        self.optimizers = optimizers
        self.summary_info = summary_info

    @property
    def param_groups(self) -> List[Dict[str, Any]]:
        groups: List[Dict[str, Any]] = []
        for opt in self.optimizers.values():
            groups.extend(opt.param_groups)
        return groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers.values():
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers.values():
            opt.step()

    def state_dict(self) -> Dict[str, Any]:
        return {name: opt.state_dict() for name, opt in self.optimizers.items()}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        for name, opt in self.optimizers.items():
            opt.load_state_dict(state_dict[name])

    def summary(self) -> Dict[str, Any]:
        return dict(self.summary_info)


def _group_by_weight_decay(
    items: List[Tuple[str, torch.nn.Parameter, str]],
    cfg: OptimConfig,
) -> List[Dict[str, Any]]:
    """Bucket parameters by their resolved role-specific weight decay."""
    buckets: Dict[float, List[torch.nn.Parameter]] = {}
    for _, param, role in items:
        default_wd = 0.0 if (role in _NO_DECAY_ROLES or param.ndim < 2) else cfg.weight_decay
        wd = cfg.role_weight_decay.get(role, default_wd)
        buckets.setdefault(wd, []).append(param)
    return [{"params": params, "weight_decay": wd} for wd, params in buckets.items()]


def _count_params(items: List[Tuple[str, torch.nn.Parameter, str]]) -> int:
    return sum(p.numel() for _, p, _ in items)


def build_optimizer(model: CausalLM, cfg: OptimConfig) -> MultiOptimizer:
    """Construct the configured optimizer (``sgd``, ``adamw``, ``muon``, or ``scion``)."""
    role_items = model.parameter_roles(trainable_only=True)
    if not role_items:
        raise ValueError("Model has no trainable parameters.")

    if cfg.name == "sgd":
        groups = _group_by_weight_decay(role_items, cfg)
        opt = SGD(
            groups,
            lr=cfg.lr,
            momentum=cfg.momentum,
            nesterov=cfg.nesterov,
        )
        return MultiOptimizer(
            {"sgd": opt},
            {"name": "sgd", "sgd_params": _count_params(role_items)},
        )

    if cfg.name == "adamw":
        groups = _group_by_weight_decay(role_items, cfg)
        opt = AdamW(groups, lr=cfg.lr, betas=cfg.betas)
        return MultiOptimizer(
            {"adamw": opt},
            {"name": "adamw", "adamw_params": _count_params(role_items)},
        )

    if cfg.name == "muon":
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("torch.optim.Muon is not available in this PyTorch version.")
        matrix_items = [
            item for item in role_items if item[1].ndim == 2 and item[2] not in _EMBED_ROLES
        ]
        aux_items = [
            item for item in role_items if not (item[1].ndim == 2 and item[2] not in _EMBED_ROLES)
        ]

        optimizers: Dict[str, Optimizer] = {}
        if matrix_items:
            matrix_groups = _group_by_weight_decay(matrix_items, cfg)
            optimizers["muon"] = torch.optim.Muon(
                matrix_groups,
                lr=cfg.matrix_lr,
                momentum=cfg.momentum,
                nesterov=cfg.nesterov,
                ns_steps=cfg.ns_steps,
            )
        if aux_items:
            aux_groups = _group_by_weight_decay(aux_items, cfg)
            optimizers["adamw"] = AdamW(aux_groups, lr=cfg.lr, betas=cfg.betas)

        return MultiOptimizer(
            optimizers,
            {
                "name": "muon",
                "muon_params": _count_params(matrix_items),
                "adamw_params": _count_params(aux_items),
            },
        )

    if cfg.name == "scion":
        # Ensure Triton/Inductor caches point to a writable directory for EPFL Scion's @torch.compile
        os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor_cache")
        from ._vendor.epfl_scion import Scion

        # Note: EPFL's Scion defines momentum as alpha in `buf = (1 - alpha) * buf + alpha * g`,
        # i.e. traditional beta=0.9 corresponds to epfl_momentum = 1.0 - 0.9 = 0.1.
        epfl_momentum = max(1e-6, 1.0 - cfg.momentum)
        unconstrained = not cfg.scion_constrained

        scion_groups: List[Dict[str, Any]] = []
        aux_items: List[Tuple[str, torch.nn.Parameter, str]] = []
        spectral_buckets: Dict[float, List[torch.nn.Parameter]] = {}
        embed_buckets: Dict[float, List[torch.nn.Parameter]] = {}

        scion_matrix_count = 0
        scion_embed_count = 0

        for name, param, role in role_items:
            if role in _EMBED_ROLES:
                if cfg.scion_embed_mode == "adamw" or param.ndim != 2:
                    aux_items.append((name, param, role))
                else:
                    rad = cfg.role_radius.get(role, cfg.scion_embed_radius)
                    embed_buckets.setdefault(rad, []).append(param)
                    scion_embed_count += param.numel()
            elif param.ndim == 2 and role not in _NO_DECAY_ROLES:
                rad = cfg.role_radius.get(role, cfg.scion_radius)
                spectral_buckets.setdefault(rad, []).append(param)
                scion_matrix_count += param.numel()
            else:
                aux_items.append((name, param, role))

        for rad, params in spectral_buckets.items():
            scion_groups.append(
                {
                    "params": params,
                    "norm": "Spectral",
                    "norm_kwargs": {"normalized": True, "steps": cfg.ns_steps},
                    "scale": rad,
                }
            )

        for rad, params in embed_buckets.items():
            if cfg.scion_embed_mode == "colnorm":
                # Embedding tables are [vocab_size, d_model], so transpose=True normalizes each token row
                scion_groups.append(
                    {
                        "params": params,
                        "norm": "ColNorm",
                        "norm_kwargs": {"normalized": False, "transpose": True},
                        "scale": rad,
                    }
                )
            elif cfg.scion_embed_mode == "sign":
                scion_groups.append(
                    {
                        "params": params,
                        "norm": "Sign",
                        "norm_kwargs": {"normalized": True},
                        "scale": rad,
                    }
                )
            else:
                raise ValueError(f"Unsupported scion_embed_mode: {cfg.scion_embed_mode!r}")

        optimizers = {}
        if scion_groups:
            optimizers["scion"] = Scion(
                scion_groups,
                lr=cfg.matrix_lr,
                momentum=epfl_momentum,
                unconstrained=unconstrained,
            )
        if aux_items:
            aux_groups = _group_by_weight_decay(aux_items, cfg)
            optimizers["adamw"] = AdamW(aux_groups, lr=cfg.lr, betas=cfg.betas)

        return MultiOptimizer(
            optimizers,
            {
                "name": "scion",
                "scion_matrix_params": scion_matrix_count,
                "scion_embed_params": scion_embed_count,
                "adamw_params": _count_params(aux_items),
                "scion_constrained": cfg.scion_constrained,
                "scion_embed_mode": cfg.scion_embed_mode,
            },
        )

    raise ValueError(f"Unknown optimizer name: {cfg.name!r}")
