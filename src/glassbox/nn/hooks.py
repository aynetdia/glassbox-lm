"""Lightweight HookPoint primitive for transparent activation tracing & interventions.

Inspired by TransformerLens: every meaningful activation inside the model passes
through a ``HookPoint`` module. During normal training, ``HookPoint.forward`` is
an identity function with negligible overhead. During analysis, external tools can
record activations or inject causal interventions (ablation, patching) by name
without modifying or duplicating the model's ``forward()`` method.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

HookFn = Callable[[torch.Tensor, str], Optional[torch.Tensor]]


class HookPoint(nn.Module):
    """Named identity module that serves as a stable attachment point for hooks."""

    def __init__(self, name: str = ""):
        super().__init__()
        self.name = name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def iter_hook_points(model: nn.Module) -> Iterable[Tuple[str, HookPoint]]:
    """Yield ``(canonical_name, module)`` for every HookPoint in ``model``."""
    for module_name, module in model.named_modules():
        if isinstance(module, HookPoint):
            yield module_name, module


def register_hook_handles(
    model: nn.Module,
    hooks: Dict[str, HookFn],
) -> List[torch.utils.hooks.RemovableHandle]:
    """Attach forward hooks by exact ``HookPoint`` name and return removable handles.

    If a hook callback returns a tensor, that tensor replaces the activation
    flowing downstream (enabling ablation and activation patching). If it
    returns ``None``, the activation passes through unmodified.
    """
    available = dict(iter_hook_points(model))
    missing = [name for name in hooks if name not in available]
    if missing:
        raise KeyError(
            f"Unknown HookPoint name(s): {missing}. "
            f"Available hook points include: {list(available.keys())[:10]}..."
        )

    handles: List[torch.utils.hooks.RemovableHandle] = []
    for name, fn in hooks.items():
        hp = available[name]

        def _make_wrapper(hook_name: str, callback: HookFn):
            def _wrapped(_module: nn.Module, _inputs: Tuple[torch.Tensor, ...], output: torch.Tensor):
                replacement = callback(output, hook_name)
                return output if replacement is None else replacement

            return _wrapped

        handles.append(hp.register_forward_hook(_make_wrapper(name, fn)))
    return handles
