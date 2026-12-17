"""Embedding geometry audits and weight singular value spectrum diagnostics.

Measures BOTH signed (``+cos``) and unsigned (``|cos|``) zero-layer nearest-neighbor
recall alongside full cosine similarity distributions for bidirectional, unidirectional,
and random entity pairs. Checking ``|cos|`` ensures that both positive clustering
(``e_a ≈ +e_b``) and antipodal pairing (``e_a ≈ -e_b``, where ``cos ≈ -1``) are detected.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..data.base import TaskBundle
from ..nn import CausalLM


@torch.no_grad()
def compute_embedding_geometry(
    model: CausalLM,
    bundle: TaskBundle,
    max_random_samples: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Audit token embedding alignment ``cos(wte[a], wte[b])`` and zero-layer NN recall.

    Only applies to single-token entities (``word_size == 1``). Emits a warning and
    returns an empty dict if called on multi-token entities or bundles without entity
    pair metadata.
    """
    if bundle.word_size != 1:
        warnings.warn(
            f"compute_embedding_geometry requires single-token entities (word_size == 1), "
            f"got word_size={bundle.word_size}; skipping embedding geometry audit.",
            stacklevel=2,
        )
        return {}

    bidir_pairs: List[Tuple[int, int]] = bundle.metadata.get("bidir_entity_pairs", [])
    unidir_pairs: List[Tuple[int, int]] = bundle.metadata.get("unidir_entity_pairs", [])
    if not bidir_pairs or not unidir_pairs:
        warnings.warn(
            "compute_embedding_geometry requires non-empty 'bidir_entity_pairs' and "
            "'unidir_entity_pairs' in bundle.metadata; skipping embedding geometry audit.",
            stacklevel=2,
        )
        return {}

    wte = model.wte.weight.detach().float()  # [V, d]
    wte_norm = F.normalize(wte, dim=-1)
    device = wte.device

    def _pair_cosines(pairs: List[Tuple[int, int]]) -> torch.Tensor:
        q = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
        t = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
        return (wte_norm[q] * wte_norm[t]).sum(dim=-1)

    bidir_cos = _pair_cosines(bidir_pairs)
    unidir_cos = _pair_cosines(unidir_pairs)

    # Off-diagonal random unpaired cosines across unseen query/target entities
    uq = torch.tensor([p[0] for p in unidir_pairs], dtype=torch.long, device=device)
    ut = torch.tensor([p[1] for p in unidir_pairs], dtype=torch.long, device=device)
    sim_mat = wte_norm[uq] @ wte_norm[ut].t()  # [N, N]
    n = sim_mat.size(0)
    off_diag = sim_mat[~torch.eye(n, dtype=torch.bool, device=device)]
    if off_diag.numel() > max_random_samples:
        rng = np.random.RandomState(seed)
        idx = torch.tensor(
            rng.choice(off_diag.numel(), size=max_random_samples, replace=False),
            dtype=torch.long,
            device=device,
        )
        random_cos = off_diag[idx]
    else:
        random_cos = off_diag

    # Zero-layer nearest-neighbor lookup in wte (excluding self):
    # - signed: highest +cos(e_q, e_v) (catches positive collapse e_a ~ +e_b)
    # - abs:    highest |cos(e_q, e_v)| (catches BOTH positive and antipodal e_a ~ -e_b!)
    all_sims = wte_norm[uq] @ wte_norm.t()  # [N, V]
    row_idx = torch.arange(n, device=device)

    signed_sims = all_sims.clone()
    signed_sims[row_idx, uq] = -1e9
    signed_target = signed_sims[row_idx, ut]
    signed_ranks = (signed_sims > signed_target.unsqueeze(-1)).sum(dim=-1).float() + 1.0
    signed_top1 = float((signed_sims.argmax(dim=-1) == ut).float().mean().item())
    signed_top5 = float(
        (signed_sims.topk(min(5, wte.size(0)), dim=-1).indices == ut.unsqueeze(-1))
        .any(dim=-1)
        .float()
        .mean()
        .item()
    )

    abs_sims = all_sims.abs()
    abs_sims[row_idx, uq] = -1e9
    abs_target = abs_sims[row_idx, ut]
    abs_ranks = (abs_sims > abs_target.unsqueeze(-1)).sum(dim=-1).float() + 1.0
    abs_top1 = float((abs_sims.argmax(dim=-1) == ut).float().mean().item())
    abs_top5 = float(
        (abs_sims.topk(min(5, wte.size(0)), dim=-1).indices == ut.unsqueeze(-1))
        .any(dim=-1)
        .float()
        .mean()
        .item()
    )

    row_norms = wte.norm(dim=-1)

    return {
        "n_bidir": len(bidir_pairs),
        "n_unidir": len(unidir_pairs),
        "bidir_cos_mean": float(bidir_cos.mean().item()),
        "bidir_cos_std": float(bidir_cos.std().item()),
        "unidir_cos_mean": float(unidir_cos.mean().item()),
        "unidir_cos_std": float(unidir_cos.std().item()),
        "unidir_abs_cos_mean": float(unidir_cos.abs().mean().item()),
        "random_cos_mean": float(random_cos.mean().item()) if random_cos.numel() > 0 else 0.0,
        "random_cos_std": float(random_cos.std().item()) if random_cos.numel() > 1 else 0.0,
        "nn_signed_top1": signed_top1,
        "nn_signed_top5": signed_top5,
        "nn_signed_mean_rank": float(signed_ranks.mean().item()),
        "nn_abs_top1": abs_top1,
        "nn_abs_top5": abs_top5,
        "nn_abs_mean_rank": float(abs_ranks.mean().item()),
        "wte_mean_row_norm": float(row_norms.mean().item()),
        "wte_std_row_norm": float(row_norms.std().item()),
        "distributions": {
            "bidir_cos": bidir_cos.cpu().tolist(),
            "unidir_cos": unidir_cos.cpu().tolist(),
            "random_cos": random_cos.cpu().tolist(),
        },
    }


@torch.no_grad()
def compute_weight_spectra(
    model: CausalLM,
    roles: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Compute singular value spectra and Roy-Vetterli effective rank for 2D weight matrices.

    Effective rank: ``erank(W) = exp(H(sigma / sum(sigma)))`` where ``H`` is Shannon entropy.
    """
    role_filter = set(roles) if roles is not None else None
    matrices: List[Dict[str, Any]] = []
    by_role: Dict[str, List[float]] = {}

    for name, param, role in model.parameter_roles(trainable_only=False):
        if param.ndim != 2:
            continue
        if role_filter is not None and role not in role_filter:
            continue

        s = torch.linalg.svdvals(param.detach().float())
        s_pos = s[s > 1e-12]
        if s_pos.numel() == 0:
            erank = 0.0
        else:
            p = s_pos / s_pos.sum()
            entropy = float(-(p * p.log()).sum().item())
            erank = float(np.exp(entropy))

        max_rank = int(min(param.shape))
        sigma_max = float(s[0].item())
        sigma_med = float(s.median().item())
        entry = {
            "name": name,
            "role": role,
            "shape": list(param.shape),
            "erank": erank,
            "max_rank": max_rank,
            "erank_ratio": erank / float(max(max_rank, 1)),
            "sigma_max": sigma_max,
            "sigma_median": sigma_med,
            "sigma_min": float(s[-1].item()),
            "spike_ratio": sigma_max / max(sigma_med, 1e-8),
            "fro_norm": float(param.detach().float().norm().item()),
            "singular_values": s.cpu().tolist(),
        }
        matrices.append(entry)
        by_role.setdefault(role, []).append(erank)

    role_summary = {
        role: {
            "count": len(vals),
            "mean_erank": float(np.mean(vals)),
        }
        for role, vals in by_role.items()
    }
    return {
        "role_summary": role_summary,
        "matrices": matrices,
    }
