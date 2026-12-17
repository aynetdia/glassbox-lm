"""Exact Direct Logit Attribution (DLA) and Logit Lens via HookPoints.

Supports both:
  - Standard Pre-LN residual streams (``StandardResidual``), and
  - Multi-stream Manifold-Constrained Hyper-Connections (``MHCResidual``),
    by propagating each sublayer's output through its exact recorded ``H_post``
    and downstream doubly stochastic ``H_res`` mixing matrices.

Works for both ``LayerNorm`` and ``RMSNorm`` final normalization layers, and
automatically decomposes ``HybridMLP`` into its symmetric and asymmetric branches.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data.base import TokenSplit
from ..nn import CausalLM, HybridMLP, RMSNorm
from .trace import run_with_cache


def _ordered_residual_steps(model: CausalLM) -> List[Tuple[str, str, int, str]]:
    """Return ordered list of ``(label, kind, layer_idx, res_prefix)`` for every residual sublayer."""
    steps: List[Tuple[str, str, int, str]] = []
    for layer_idx, block in enumerate(model.blocks):
        steps.append((f"L{layer_idx}.attn", "attn", layer_idx, f"blocks.{layer_idx}.attn_res"))
        if block.mlp_res is not None:
            steps.append((f"L{layer_idx}.mlp", "mlp", layer_idx, f"blocks.{layer_idx}.mlp_res"))
    return steps


def _linearize_final_norm(
    ln_f: nn.Module,
    final_resid: torch.Tensor,
) -> Tuple[Any, Optional[torch.Tensor]]:
    """Return ``(linear_fn, bias_vec)`` so ``ln_f(sum_i c_i) == bias_vec + sum_i linear_fn(c_i)``.

    Freezes the per-example scalar normalization denominator computed on ``final_resid``.
    """
    x_f = final_resid.float()
    if isinstance(ln_f, RMSNorm):
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + ln_f.eps)  # [B, 1]
        gamma = ln_f.weight.float()  # [d]

        def _apply_rms(comp: torch.Tensor) -> torch.Tensor:
            return comp.float() * inv_rms * gamma

        return _apply_rms, None

    if isinstance(ln_f, nn.LayerNorm):
        var = x_f.var(dim=-1, unbiased=False, keepdim=True)
        inv_std = torch.rsqrt(var + ln_f.eps)  # [B, 1]
        gamma = ln_f.weight.float() if ln_f.weight is not None else torch.ones_like(x_f[0])
        beta = ln_f.bias.float() if ln_f.bias is not None else None

        def _apply_ln(comp: torch.Tensor) -> torch.Tensor:
            c_f = comp.float()
            return (c_f - c_f.mean(dim=-1, keepdim=True)) * inv_std * gamma

        return _apply_ln, beta

    raise TypeError(f"Unsupported final_norm type for exact DLA: {type(ln_f).__name__}")


def _extract_effective_components(
    model: CausalLM,
    cache: Dict[str, torch.Tensor],
    steps: List[Tuple[str, str, int, str]],
    pred_pos: int,
) -> List[Tuple[str, str, Optional[int], torch.Tensor]]:
    """Decompose ``resid_final[:, pred_pos, :]`` into exact additive ``[B, d]`` components.

    For ``StandardResidual``, every sublayer contributes ``1.0 * sublayer_out``.
    For ``MHCResidual``, each sublayer's exact effective scalar weight into the
    mean-collapsed final stream is computed backward through ``H_res`` and ``H_post``.
    """
    embed_vec = cache["hook_embed"][:, pred_pos, :]  # [B, d]
    bsz = embed_vec.size(0)
    device = embed_vec.device

    if not model.is_mhc:
        components: List[Tuple[str, str, Optional[int], torch.Tensor]] = [
            ("embed", "embed", None, embed_vec)
        ]
        for label, kind, layer_idx, res_prefix in steps:
            sub_out = cache[f"{res_prefix}.hook_sublayer_out"][:, pred_pos, :]
            components.append((label, kind, layer_idx, sub_out))
        return components

    # Exact backward propagation through mHC stream mixing matrices:
    # Final collapse is uniform mean across n streams: w_end = [1/n, ..., 1/n]
    n = model.num_streams
    w = torch.full((bsz, n), 1.0 / float(n), device=device, dtype=torch.float32)  # [B, n]
    step_coeffs: List[torch.Tensor] = [torch.empty(0)] * len(steps)

    for idx in range(len(steps) - 1, -1, -1):
        _, _, _, res_prefix = steps[idx]
        h_post = cache[f"{res_prefix}.hook_h_post"][:, pred_pos, :].float()  # [B, n]
        h_res = cache[f"{res_prefix}.hook_h_res"][:, pred_pos, :, :].float()  # [B, n, n]

        # Scalar multiplier of sublayer output u_k into final mean-collapsed stream: w^T H_post
        step_coeffs[idx] = (w * h_post).sum(dim=-1, keepdim=True)  # [B, 1]
        # Propagate stream weights backward across H_res: w <- w @ H_res
        w = torch.matmul(w.unsqueeze(1), h_res).squeeze(1)  # [B, n]

    embed_coeff = w.sum(dim=-1, keepdim=True)  # [B, 1] (identically 1.0 for doubly stochastic H_res)
    components = [("embed", "embed", None, (embed_coeff * embed_vec.float()).to(embed_vec.dtype))]
    for idx, (label, kind, layer_idx, res_prefix) in enumerate(steps):
        sub_out = cache[f"{res_prefix}.hook_sublayer_out"][:, pred_pos, :]
        eff = (step_coeffs[idx] * sub_out.float()).to(sub_out.dtype)
        components.append((label, kind, layer_idx, eff))
    return components


@torch.no_grad()
def compute_direct_logit_attribution(
    model: CausalLM,
    split: TokenSplit,
    device: torch.device | str,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Compute exact Direct Logit Attribution (DLA) and Logit Lens on a ``TokenSplit``.

    Returns a dictionary containing:
      - ``components``: list of dicts ``{name, kind, layer, target_logit, self_logit}``
      - ``hybrid_branches``: optional per-layer symmetric vs. asymmetric branch breakdown
      - ``logit_lens``: list of dicts ``{stage, target_logit, self_logit}`` tracking
        intermediate predictions through the network depth
      - ``totals``: summed target/self logits for ``embed``, ``attn``, ``mlp``, ``bias``,
        plus ``max_reconstruction_error`` verifying exactness
    """
    model.eval()
    loader = DataLoader(split, batch_size=batch_size, shuffle=False)
    k = split.word_size
    pred_pos = -(k + 1)
    target_pos = -k

    steps = _ordered_residual_steps(model)
    hook_names: List[str] = ["hook_embed", "hook_resid_final"]
    for _, _, _, res_prefix in steps:
        hook_names.extend([f"{res_prefix}.hook_sublayer_out", f"{res_prefix}.hook_resid_out"])
        if model.is_mhc:
            hook_names.extend([f"{res_prefix}.hook_h_post", f"{res_prefix}.hook_h_res"])

    hybrid_layers = [
        idx for idx, blk in enumerate(model.blocks) if isinstance(blk.mlp, HybridMLP)
    ]
    for idx in hybrid_layers:
        hook_names.extend([f"blocks.{idx}.mlp.hook_sym_out", f"blocks.{idx}.mlp.hook_asym_out"])

    w_u = model.lm_head.weight.detach().float()  # [V, d]
    w_u_mean = w_u.mean(dim=0, keepdim=True)  # [1, d]

    comp_meta: List[Tuple[str, str, Optional[int]]] = [("embed", "embed", None)] + [
        (label, kind, layer_idx) for label, kind, layer_idx, _ in steps
    ]
    sum_target = np.zeros(len(comp_meta), dtype=np.float64)
    sum_self = np.zeros(len(comp_meta), dtype=np.float64)
    sum_bias_target = 0.0
    sum_bias_self = 0.0
    has_bias = False

    # Optional HybridMLP sym/asym sub-branch accumulators (only created if HybridMLP is present)
    sum_hybrid_sym_t: Optional[Dict[int, float]] = None
    sum_hybrid_asym_t: Optional[Dict[int, float]] = None
    if hybrid_layers:
        sum_hybrid_sym_t = {idx: 0.0 for idx in hybrid_layers}
        sum_hybrid_asym_t = {idx: 0.0 for idx in hybrid_layers}

    # Logit Lens stages: embed + after every residual sublayer
    lens_stages = ["embed"] + [label for label, _, _, _ in steps]
    lens_target = np.zeros(len(lens_stages), dtype=np.float64)
    lens_self = np.zeros(len(lens_stages), dtype=np.float64)

    max_recon_err = 0.0
    total = 0

    for input_ids, _ in loader:
        input_ids = input_ids.to(device)
        bsz = input_ids.size(0)
        total += bsz

        exact_logits, cache = run_with_cache(model, input_ids, names=hook_names)
        exact_pred_logits = exact_logits[:, pred_pos, :].float()  # [B, V]
        final_resid = cache["hook_resid_final"][:, pred_pos, :]  # [B, d]

        linear_norm, beta = _linearize_final_norm(model.ln_f, final_resid)
        components = _extract_effective_components(model, cache, steps, pred_pos)

        targets = input_ids[:, target_pos]
        queries = input_ids[:, 0]
        w_t = w_u[targets] - w_u_mean  # [B, d]
        w_q = w_u[queries] - w_u_mean  # [B, d]

        recon = torch.zeros_like(final_resid, dtype=torch.float32)
        if beta is not None:
            has_bias = True
            recon = recon + beta.unsqueeze(0)
            sum_bias_target += float((beta.unsqueeze(0) * w_t).sum().item())
            sum_bias_self += float((beta.unsqueeze(0) * w_q).sum().item())

        for i, (_, _, _, comp_vec) in enumerate(components):
            normed = linear_norm(comp_vec)
            recon = recon + normed
            sum_target[i] += float((normed * w_t).sum().item())
            sum_self[i] += float((normed * w_q).sum().item())

        # Verify exactness against true model logits
        recon_logits = F.linear(recon, w_u)
        err = float((recon_logits - exact_pred_logits).abs().max().item())
        if err > max_recon_err:
            max_recon_err = err

        # Decompose HybridMLP branches when present
        if hybrid_layers and sum_hybrid_sym_t is not None and sum_hybrid_asym_t is not None:
            for idx in hybrid_layers:
                sym_vec = cache[f"blocks.{idx}.mlp.hook_sym_out"][:, pred_pos, :]
                asym_vec = cache[f"blocks.{idx}.mlp.hook_asym_out"][:, pred_pos, :]
                sum_hybrid_sym_t[idx] += float((linear_norm(sym_vec) * w_t).sum().item())
                sum_hybrid_asym_t[idx] += float((linear_norm(asym_vec) * w_t).sum().item())

        # Logit Lens: apply ln_f + centered unembedding at every intermediate residual stream
        emb_ln = model.ln_f(cache["hook_embed"][:, pred_pos, :]).float()
        lens_target[0] += float((emb_ln * w_t).sum().item())
        lens_self[0] += float((emb_ln * w_q).sum().item())

        for s_idx, (_, _, _, res_prefix) in enumerate(steps, start=1):
            resid_after = cache[f"{res_prefix}.hook_resid_out"][:, pred_pos, :]
            if model.is_mhc:
                resid_after = resid_after.mean(dim=1)  # [B, n, d] -> [B, d]
            stage_ln = model.ln_f(resid_after).float()
            lens_target[s_idx] += float((stage_ln * w_t).sum().item())
            lens_self[s_idx] += float((stage_ln * w_q).sum().item())

    denom = float(max(total, 1))
    comp_records = [
        {
            "name": name,
            "kind": kind,
            "layer": layer_idx,
            "target_logit": float(sum_target[i] / denom),
            "self_logit": float(sum_self[i] / denom),
        }
        for i, (name, kind, layer_idx) in enumerate(comp_meta)
    ]
    if has_bias:
        comp_records.append(
            {
                "name": "ln_f.bias",
                "kind": "bias",
                "layer": None,
                "target_logit": float(sum_bias_target / denom),
                "self_logit": float(sum_bias_self / denom),
            }
        )

    totals = {
        "embed_target_logit": sum(c["target_logit"] for c in comp_records if c["kind"] == "embed"),
        "attn_target_logit": sum(c["target_logit"] for c in comp_records if c["kind"] == "attn"),
        "mlp_target_logit": sum(c["target_logit"] for c in comp_records if c["kind"] == "mlp"),
        "bias_target_logit": sum(c["target_logit"] for c in comp_records if c["kind"] == "bias"),
        "total_target_logit": sum(c["target_logit"] for c in comp_records),
        "max_reconstruction_error": max_recon_err,
    }

    result: Dict[str, Any] = {
        "n": total,
        "components": comp_records,
        "totals": totals,
        "logit_lens": [
            {
                "stage": stage,
                "target_logit": float(lens_target[i] / denom),
                "self_logit": float(lens_self[i] / denom),
            }
            for i, stage in enumerate(lens_stages)
        ],
    }
    if hybrid_layers and sum_hybrid_sym_t is not None and sum_hybrid_asym_t is not None:
        result["hybrid_branches"] = [
            {
                "layer": idx,
                "sym_target_logit": float(sum_hybrid_sym_t[idx] / denom),
                "asym_target_logit": float(sum_hybrid_asym_t[idx] / denom),
            }
            for idx in hybrid_layers
        ]
    return result
