"""High-level diagnostic report runner combining attribution, causal interventions, geometry, spectra, and plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from ..data.base import TaskBundle
from ..nn import CausalLM
from .attribution import compute_direct_logit_attribution
from .geometry import compute_embedding_geometry, compute_weight_spectra
from .interventions import run_activation_patching, run_sublayer_ablation
from .viz import generate_diagnostic_report


def make_periodic_dla_callback(split_names: Optional[List[str]] = None):
    """Build a lightweight ``Trainer`` eval callback that logs Attn/MLP DLA over training."""
    target_splits = split_names or ["unidir_seen", "unidir_unseen"]

    def _callback(model: CausalLM, bundle: TaskBundle, _epoch: int, device: torch.device) -> Dict[str, Any]:
        summary: Dict[str, float] = {}
        for s_name in target_splits:
            if s_name not in bundle.splits:
                continue
            dla = compute_direct_logit_attribution(model, bundle.splits[s_name], device=device)
            prefix = "seen" if s_name == "unidir_seen" else ("unseen" if s_name == "unidir_unseen" else s_name)
            summary[f"{prefix}_attn"] = dla["totals"]["attn_target_logit"]
            summary[f"{prefix}_mlp"] = dla["totals"]["mlp_target_logit"]
            summary[f"{prefix}_embed"] = dla["totals"]["embed_target_logit"]
        return {"dla_summary": summary}

    return _callback


def run_full_analysis(
    model: CausalLM,
    bundle: TaskBundle,
    device: torch.device | str,
    run_name: str = "run",
    split_names: Optional[List[str]] = None,
    ablation_mode: str = "mean",
    history: Optional[List[Dict[str, Any]]] = None,
    out_dir: Optional[str | Path] = None,
    render_plots: bool = True,
) -> Dict[str, Any]:
    """Run full post-hoc diagnostics (DLA, Logit Lens, Ablation, Patching, Geometry, Spectra) and render plots."""
    active_splits = [
        s for s in (split_names or ["unidir_seen", "unidir_unseen"]) if s in bundle.splits
    ]

    dla_results = {
        s: compute_direct_logit_attribution(model, bundle.splits[s], device=device)
        for s in active_splits
    }
    ablation_results = {
        s: run_sublayer_ablation(model, bundle.splits[s], device=device, mode=ablation_mode)
        for s in active_splits
    }
    patching_results = {
        s: run_activation_patching(model, bundle.splits[s], device=device)
        for s in active_splits
    }
    emb_geom = compute_embedding_geometry(model, bundle)
    spectra = compute_weight_spectra(model)

    report: Dict[str, Any] = {
        "name": run_name,
        "dla": dla_results,
        "ablation": ablation_results,
        "patching": patching_results,
        "embedding_geometry": emb_geom,
        "weight_spectra": spectra,
    }
    if history is not None:
        report["history"] = history

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        # Save JSON summary (exclude raw history duplication if metrics.jsonl already exists)
        json_payload = {k: v for k, v in report.items() if k != "history"}
        with (out_path / "analysis.json").open("w", encoding="utf-8") as f:
            json.dump(json_payload, f, indent=2)
        if render_plots:
            saved_plots = generate_diagnostic_report(report, out_dir=out_path / "plots")
            report["saved_plots"] = {k: str(v) for k, v in saved_plots.items()}

    return report
