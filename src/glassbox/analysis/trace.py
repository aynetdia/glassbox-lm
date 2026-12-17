"""Hook-based activation capture and intervention helpers (zero duplicated forward loops)."""

from __future__ import annotations

from typing import Callable, Dict, Iterable, Optional, Tuple

import torch

from ..nn import CausalLM, HookPoint, iter_hook_points, register_hook_handles
from ..nn.hooks import HookFn


def _resolve_hook_names(
    model: CausalLM,
    names: Optional[Iterable[str]] = None,
    name_filter: Optional[Callable[[str], bool]] = None,
) -> list[str]:
    all_names = [name for name, _ in iter_hook_points(model)]
    if names is not None:
        return list(names)
    if name_filter is not None:
        return [name for name in all_names if name_filter(name)]
    return all_names


@torch.no_grad()
def run_with_cache(
    model: CausalLM,
    input_ids: torch.Tensor,
    names: Optional[Iterable[str]] = None,
    name_filter: Optional[Callable[[str], bool]] = None,
    to_cpu: bool = False,
    attn_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Run ``model(input_ids)`` once and record activations at selected ``HookPoint``s.

    Returns ``(logits, cache)`` where ``cache`` maps each hook name to its detached
    tensor output.
    """
    target_names = _resolve_hook_names(model, names=names, name_filter=name_filter)
    cache: Dict[str, torch.Tensor] = {}

    def _capture(tensor: torch.Tensor, hook_name: str) -> None:
        val = tensor.detach()
        cache[hook_name] = val.cpu() if to_cpu else val.clone()

    hooks: Dict[str, HookFn] = {name: _capture for name in target_names}
    handles = register_hook_handles(model, hooks)
    try:
        logits = model(input_ids, attn_mask=attn_mask)
    finally:
        for h in handles:
            h.remove()
    return logits, cache


@torch.no_grad()
def run_with_hooks(
    model: CausalLM,
    input_ids: torch.Tensor,
    hooks: Dict[str, HookFn],
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run ``model(input_ids)`` with active forward intervention hooks and guaranteed cleanup."""
    handles = register_hook_handles(model, hooks)
    try:
        return model(input_ids, attn_mask=attn_mask)
    finally:
        for h in handles:
            h.remove()
