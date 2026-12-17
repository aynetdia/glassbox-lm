"""Causal interventions via HookPoints: sublayer ablation (necessity) & activation patching (sufficiency).

Both functions accept any mapping of ``{display_label: hook_point_name}``, so newly
added model branches or custom sublayers can be tested causally without editing this file.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.base import TokenSplit
from ..nn import CausalLM
from .trace import run_with_cache, run_with_hooks


def default_sublayer_hooks(model: CausalLM) -> Dict[str, str]:
    """Return ``{label: hook_name}`` for every Attention and MLP sublayer output in ``model``."""
    targets: Dict[str, str] = {}
    for idx, block in enumerate(model.blocks):
        targets[f"L{idx}.attn"] = f"blocks.{idx}.attn_res.hook_sublayer_out"
        if block.mlp_res is not None:
            targets[f"L{idx}.mlp"] = f"blocks.{idx}.mlp_res.hook_sublayer_out"
    return targets


def _target_logit_and_acc(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pred_pos: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-example centered target logit and Top-1 correctness at ``pred_pos``."""
    pred_logits = logits[:, pred_pos, :].float()  # [B, V]
    row_idx = torch.arange(pred_logits.size(0), device=pred_logits.device)
    t_logit = pred_logits[row_idx, targets] - pred_logits.mean(dim=-1)
    correct = (pred_logits.argmax(dim=-1) == targets).float()
    return t_logit, correct


@torch.no_grad()
def run_sublayer_ablation(
    model: CausalLM,
    split: TokenSplit,
    device: torch.device | str,
    mode: Literal["mean", "zero"] = "mean",
    hook_targets: Optional[Dict[str, str]] = None,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Knock out each target hook point (zero or dataset-mean) to test causal necessity.

    Ablates across all token positions in the sequence so both direct writes to
    ``lm_head`` and indirect upstream paths feeding later layers are disrupted.
    """
    if mode not in ("mean", "zero"):
        raise ValueError(f"Unsupported ablation mode: {mode!r}. Expected 'mean' or 'zero'.")

    model.eval()
    targets_map = hook_targets if hook_targets is not None else default_sublayer_hooks(model)
    loader = DataLoader(split, batch_size=batch_size, shuffle=False)
    k = split.word_size
    pred_pos = -(k + 1)
    target_pos = -k

    # Pass 1: clean baseline + dataset mean activation per hook point (if mode == 'mean')
    clean_logits_sum = 0.0
    clean_correct_sum = 0.0
    total = 0
    mean_accum: Dict[str, torch.Tensor] = {}

    for input_ids, _ in loader:
        input_ids = input_ids.to(device)
        targets = input_ids[:, target_pos]
        bsz = input_ids.size(0)
        total += bsz

        if mode == "mean":
            logits, cache = run_with_cache(model, input_ids, names=list(targets_map.values()))
            for hook_name, act in cache.items():
                batch_sum = act.float().sum(dim=0, keepdim=True)  # [1, T, ...]
                mean_accum[hook_name] = (
                    batch_sum if hook_name not in mean_accum else mean_accum[hook_name] + batch_sum
                )
        else:
            logits = model(input_ids)

        t_logit, correct = _target_logit_and_acc(logits, targets, pred_pos)
        clean_logits_sum += float(t_logit.sum().item())
        clean_correct_sum += float(correct.sum().item())

    denom = float(max(total, 1))
    baseline_logit = clean_logits_sum / denom
    baseline_acc = clean_correct_sum / denom
    mean_acts = {name: (s / denom) for name, s in mean_accum.items()}

    # Pass 2: ablate one hook point at a time
    results: List[Dict[str, Any]] = []
    for label, hook_name in targets_map.items():
        abl_logit_sum = 0.0
        abl_correct_sum = 0.0

        def _make_ablate_fn(h_name: str):
            def _ablate(act: torch.Tensor, _name: str) -> torch.Tensor:
                if mode == "zero":
                    return torch.zeros_like(act)
                return mean_acts[h_name].to(device=act.device, dtype=act.dtype).expand_as(act)

            return _ablate

        ablate_fn = _make_ablate_fn(hook_name)
        for input_ids, _ in loader:
            input_ids = input_ids.to(device)
            targets = input_ids[:, target_pos]
            logits = run_with_hooks(model, input_ids, hooks={hook_name: ablate_fn})
            t_logit, correct = _target_logit_and_acc(logits, targets, pred_pos)
            abl_logit_sum += float(t_logit.sum().item())
            abl_correct_sum += float(correct.sum().item())

        abl_logit = abl_logit_sum / denom
        abl_acc = abl_correct_sum / denom
        results.append(
            {
                "label": label,
                "hook_name": hook_name,
                "ablated_acc": abl_acc,
                "acc_drop": baseline_acc - abl_acc,
                "ablated_logit": abl_logit,
                "logit_drop": baseline_logit - abl_logit,
            }
        )

    return {
        "mode": mode,
        "n": total,
        "baseline_acc": baseline_acc,
        "baseline_logit": baseline_logit,
        "results": results,
    }


def _make_derangement(n: int, seed: int = 0) -> torch.Tensor:
    """Return a permutation of ``0..n-1`` with no fixed points (``perm[i] != i``)."""
    if n < 2:
        raise ValueError("Activation patching requires at least 2 examples in the split.")
    rng = np.random.RandomState(seed)
    perm = np.arange(n)
    # Guaranteed derangement via cyclic shift after random shuffle of indices
    order = rng.permutation(n)
    shifted = np.roll(order, 1)
    perm[order] = shifted
    return torch.tensor(perm, dtype=torch.long)


@torch.no_grad()
def run_activation_patching(
    model: CausalLM,
    split: TokenSplit,
    device: torch.device | str,
    hook_targets: Optional[Dict[str, str]] = None,
    batch_size: int = 128,
    seed: int = 0,
) -> Dict[str, Any]:
    """Patch clean activations into corrupted prompts to test causal sufficiency.

    Constructs corrupted prompts by pairing each clean prompt's relation token with
    a different entity from the same split (guaranteed derangement). For each hook
    point, copies the clean activation into the corrupted forward pass and measures:
      - ``logit_recovery`` = ``(patched - corrupt) / (clean - corrupt)``
      - ``raw_logit_gain`` = ``patched - corrupt``
      - ``patched_acc``    = fraction of corrupted prompts flipped to predict the clean target
    """
    model.eval()
    targets_map = hook_targets if hook_targets is not None else default_sublayer_hooks(model)
    k = split.word_size
    pred_pos = -(k + 1)
    target_pos = -k

    clean_ids_all = split.input_ids  # [N, T]
    n = clean_ids_all.size(0)
    perm = _make_derangement(n, seed=seed)

    # Corrupted prompt replaces query entity tokens [:k] with another example's entity tokens,
    # preserving each prompt's relation token at index k.
    corrupt_ids_all = clean_ids_all.clone()
    corrupt_ids_all[:, :k] = clean_ids_all[perm, :k]

    clean_logit_sum = 0.0
    corrupt_logit_sum = 0.0
    clean_acc_sum = 0.0
    corrupt_acc_sum = 0.0

    patched_logit_sums = {label: 0.0 for label in targets_map}
    patched_acc_sums = {label: 0.0 for label in targets_map}

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        clean_batch = clean_ids_all[start:end].to(device)
        corrupt_batch = corrupt_ids_all[start:end].to(device)
        clean_targets = clean_batch[:, target_pos]

        clean_logits, clean_cache = run_with_cache(
            model, clean_batch, names=list(targets_map.values())
        )
        c_logit, c_acc = _target_logit_and_acc(clean_logits, clean_targets, pred_pos)
        clean_logit_sum += float(c_logit.sum().item())
        clean_acc_sum += float(c_acc.sum().item())

        corrupt_logits = model(corrupt_batch)
        bad_logit, bad_acc = _target_logit_and_acc(corrupt_logits, clean_targets, pred_pos)
        corrupt_logit_sum += float(bad_logit.sum().item())
        corrupt_acc_sum += float(bad_acc.sum().item())

        for label, hook_name in targets_map.items():
            clean_act = clean_cache[hook_name]
            patched_logits = run_with_hooks(
                model,
                corrupt_batch,
                hooks={hook_name: lambda _act, _n, ca=clean_act: ca},
            )
            p_logit, p_acc = _target_logit_and_acc(patched_logits, clean_targets, pred_pos)
            patched_logit_sums[label] += float(p_logit.sum().item())
            patched_acc_sums[label] += float(p_acc.sum().item())

    denom = float(n)
    mean_clean_logit = clean_logit_sum / denom
    mean_corrupt_logit = corrupt_logit_sum / denom
    logit_gap = mean_clean_logit - mean_corrupt_logit

    results: List[Dict[str, Any]] = []
    for label, hook_name in targets_map.items():
        p_logit = patched_logit_sums[label] / denom
        p_acc = patched_acc_sums[label] / denom
        raw_gain = p_logit - mean_corrupt_logit
        recovery = (raw_gain / logit_gap) if abs(logit_gap) > 1e-6 else 0.0
        results.append(
            {
                "label": label,
                "hook_name": hook_name,
                "patched_acc": p_acc,
                "patched_logit": p_logit,
                "raw_logit_gain": raw_gain,
                "logit_recovery": recovery,
            }
        )

    return {
        "n": n,
        "clean_acc": clean_acc_sum / denom,
        "corrupt_acc": corrupt_acc_sum / denom,
        "clean_logit": mean_clean_logit,
        "corrupt_logit": mean_corrupt_logit,
        "results": results,
    }
