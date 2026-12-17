"""Extensible visual diagnostics for glassbox-lm.

Every plotting function takes a plain results dictionary and returns a
``matplotlib.figure.Figure`` (or ``None`` if its required section is absent).
Register custom plots in ``PLOT_REGISTRY`` to include them automatically in
``generate_diagnostic_report``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PlotFn = Callable[[Dict[str, Any]], Optional[plt.Figure]]

KIND_COLORS = {
    "embed": "#4a5568",
    "attn": "#2b6cb0",
    "mlp": "#2f855a",
    "bias": "#d69e2e",
}

ROLE_COLORS = {
    "embed": "#4a5568",
    "pos_embed": "#319795",
    "lm_head": "#718096",
    "attn_qk": "#3182ce",
    "attn_ov": "#dd6b20",
    "mlp_sym": "#2f855a",
    "mlp_asym": "#805ad5",
    "mhc": "#d53f8c",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.25)


def plot_training_dynamics(results: Dict[str, Any]) -> Optional[plt.Figure]:
    """Plot train loss, split accuracies, and (if logged) unseen rank + Attn/MLP DLA over epochs."""
    history: List[Dict[str, Any]] = results.get("history") or []
    if len(history) < 2:
        return None

    epochs = [r["epoch"] for r in history]
    train_loss = [max(float(r.get("train_loss", np.nan)), 1e-7) for r in history]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3), dpi=150)

    # Panel A: Train Loss vs. Validation Loss (unidir_unseen)
    ax = axes[0]
    ax.plot(epochs, train_loss, color="#2b6cb0", linewidth=2.0, label="Train Loss")
    unseen_vals = [r.get("splits", {}).get("unidir_unseen", {}).get("loss") for r in history]
    if any(v is not None for v in unseen_vals):
        ys = [max(float(v), 1e-7) if v is not None else np.nan for v in unseen_vals]
        ax.plot(epochs, ys, label="Val Loss (unidir_unseen)", color="#c53030", linestyle="--", linewidth=2.0)
    ax.set_yscale("log")
    ax.set_title("A. Train vs. Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss (log)")
    ax.legend(framealpha=0.9, fontsize=8.5)
    _style_ax(ax)

    # Panel B: Key Split Accuracies
    ax = axes[1]
    split_specs = [
        ("unidir_seen", "accuracy", "Seen (Top-1)", "#2b6cb0", "-"),
        ("unidir_unseen", "accuracy", "Unseen (Top-1)", "#2f855a", "-"),
        ("unidir_unseen", "top5", "Unseen (Top-5)", "#38a169", "--"),
        ("collision", "accuracy", "Collision Rate", "#c53030", ":"),
    ]
    plotted_any = False
    for s_name, metric_key, label, color, ls in split_specs:
        vals = [r.get("splits", {}).get(s_name, {}).get(metric_key) for r in history]
        if any(v is not None for v in vals):
            ys = [v * 100.0 if v is not None else np.nan for v in vals]
            ax.plot(epochs, ys, label=label, color=color, linestyle=ls, linewidth=2.0)
            plotted_any = True
    ax.set_ylim(-3, 105)
    ax.set_title("B. Behavioral Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Rate (%)")
    if plotted_any:
        ax.legend(framealpha=0.9, fontsize=8.5)
    _style_ax(ax)

    # Panel C: Unseen Mean Rank & Periodic Attn vs. MLP DLA (if logged)
    ax = axes[2]
    has_dla_hist = any("dla_summary" in r for r in history)
    if has_dla_hist:
        seen_attn = [r.get("dla_summary", {}).get("seen_attn", np.nan) for r in history]
        seen_mlp = [r.get("dla_summary", {}).get("seen_mlp", np.nan) for r in history]
        unseen_attn = [r.get("dla_summary", {}).get("unseen_attn", np.nan) for r in history]
        unseen_mlp = [r.get("dla_summary", {}).get("unseen_mlp", np.nan) for r in history]
        ax.plot(epochs, seen_attn, color="#2b6cb0", linestyle="-", linewidth=1.8, label="Seen Attn DLA")
        ax.plot(epochs, seen_mlp, color="#2f855a", linestyle="-", linewidth=1.8, label="Seen MLP DLA")
        ax.plot(epochs, unseen_attn, color="#63b3ed", linestyle="--", linewidth=1.8, label="Unseen Attn DLA")
        ax.plot(epochs, unseen_mlp, color="#68d391", linestyle="--", linewidth=1.8, label="Unseen MLP DLA")
        ax.axhline(0.0, color="#718096", linewidth=0.8)
        ax.set_title("C. Direct Logit Attribution Over Time")
        ax.set_ylabel("Centered Target Logit Contribution")
        ax.legend(framealpha=0.9, fontsize=8.0)
    else:
        ranks = [r.get("splits", {}).get("unidir_unseen", {}).get("mean_rank", np.nan) for r in history]
        ax.plot(epochs, ranks, color="#805ad5", linewidth=2.0, label="Unseen Mean Rank")
        ax.set_title("C. Unseen Target Mean Rank")
        ax.set_ylabel("Mean Rank (lower is better)")
        ax.legend(framealpha=0.9, fontsize=8.5)
    ax.set_xlabel("Epoch")
    _style_ax(ax)

    fig.suptitle("Training Dynamics", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_direct_logit_attribution(results: Dict[str, Any]) -> Optional[plt.Figure]:
    """Side-by-side diverging bar chart of per-component DLA across available splits."""
    dla_by_split: Dict[str, Dict[str, Any]] = results.get("dla") or {}
    if not dla_by_split:
        return None

    split_names = list(dla_by_split.keys())
    fig, axes = plt.subplots(1, len(split_names), figsize=(6.8 * len(split_names), 4.6), dpi=150, squeeze=False)

    for col, split_name in enumerate(split_names):
        ax = axes[0, col]
        dla = dla_by_split[split_name]
        comps = dla["components"]
        labels = [c["name"] for c in comps]
        vals = [c["target_logit"] for c in comps]
        colors = [KIND_COLORS.get(c["kind"], "#718096") for c in comps]

        x = np.arange(len(labels))
        bars = ax.bar(x, vals, color=colors, edgecolor="#1a202c", linewidth=0.5, alpha=0.9)
        ax.axhline(0.0, color="#2d3748", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8.5)
        ax.set_ylabel("Centered Target Logit Contribution")
        ax.set_title(f"Direct Logit Attribution — {split_name}")
        _style_ax(ax)

        totals = dla["totals"]
        badge = (
            f"Attn: {totals['attn_target_logit']:+.2f}\n"
            f"MLP:  {totals['mlp_target_logit']:+.2f}\n"
            f"Emb:  {totals['embed_target_logit']:+.2f}\n"
            f"Recon err: {totals['max_reconstruction_error']:.1e}"
        )
        ax.text(
            0.98,
            0.97,
            badge,
            transform=ax.transAxes,
            va="top",
            ha="right",
            fontsize=8.0,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7fafc", edgecolor="#cbd5e0", alpha=0.94),
        )

        # Add headroom so bar annotations and badge never collide
        y_lo, y_hi = ax.get_ylim()
        span = max(y_hi - y_lo, 1e-3)
        ax.set_ylim(y_lo - (0.08 * span if y_lo < 0 else 0.0), y_hi + 0.16 * span)

        # Annotate standout bars
        v_span = max(abs(v) for v in vals) if vals else 1.0
        for b, v in zip(bars, vals):
            if abs(v) >= 0.15 * v_span and abs(v) >= 0.25:
                va = "bottom" if v >= 0 else "top"
                offset = 0.03 * v_span if v >= 0 else -0.03 * v_span
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + offset,
                    f"{v:+.1f}",
                    ha="center",
                    va=va,
                    fontsize=7.5,
                )

    fig.suptitle("Direct Logit Attribution", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_logit_lens(results: Dict[str, Any]) -> Optional[plt.Figure]:
    """Layer-by-layer Logit Lens trajectory of target logit vs. query self-echo logit."""
    dla_by_split: Dict[str, Dict[str, Any]] = results.get("dla") or {}
    if not dla_by_split:
        return None

    split_names = list(dla_by_split.keys())
    fig, axes = plt.subplots(1, len(split_names), figsize=(6.5 * len(split_names), 4.2), dpi=150, squeeze=False)

    for col, split_name in enumerate(split_names):
        ax = axes[0, col]
        lens = dla_by_split[split_name].get("logit_lens") or []
        stages = [item["stage"] for item in lens]
        t_vals = [item["target_logit"] for item in lens]
        s_vals = [item["self_logit"] for item in lens]

        x = np.arange(len(stages))
        ax.plot(x, t_vals, marker="o", linewidth=2.0, color="#2f855a", label="Target Token Logit")
        ax.plot(x, s_vals, marker="s", linewidth=2.0, linestyle="--", color="#c53030", label="Query Self-Echo Logit")
        ax.axhline(0.0, color="#718096", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(stages, rotation=35, ha="right", fontsize=8.5)
        ax.set_ylabel("Centered Logit")
        ax.set_title(f"Logit Lens — {split_name}")
        ax.legend(framealpha=0.9, fontsize=8.5)
        _style_ax(ax)

    fig.suptitle("Logit Lens Depth Trajectory", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_causal_interventions(results: Dict[str, Any]) -> Optional[plt.Figure]:
    """Compare Mean-Ablation Logit Drop (Necessity) + DLA overlay vs. Activation Patching (Sufficiency)."""
    ablation_by_split: Dict[str, Dict[str, Any]] = results.get("ablation") or {}
    patching_by_split: Dict[str, Dict[str, Any]] = results.get("patching") or {}
    dla_by_split: Dict[str, Dict[str, Any]] = results.get("dla") or {}

    split_names = sorted(set(ablation_by_split.keys()) | set(patching_by_split.keys()))
    if not split_names:
        return None

    n_rows = len(split_names)
    fig, axes = plt.subplots(n_rows, 2, figsize=(13.5, 4.0 * n_rows), dpi=150, squeeze=False)

    for row, split_name in enumerate(split_names):
        # Panel A: Ablation Drop (Necessity) + DLA marker overlay
        ax_abl = axes[row, 0]
        abl = ablation_by_split.get(split_name)
        if abl and abl.get("results"):
            items = abl["results"]
            labels = [it["label"] for it in items]
            drops = [it["logit_drop"] for it in items]
            colors = [KIND_COLORS["attn"] if ".attn" in lbl else KIND_COLORS["mlp"] for lbl in labels]
            x = np.arange(len(labels))
            ax_abl.bar(x, drops, color=colors, edgecolor="#1a202c", linewidth=0.5, alpha=0.85, label="Ablation Logit Drop (Total Effect)")

            # Overlay direct DLA effect if available so indirect circuits stand out visually
            if split_name in dla_by_split:
                dla_map = {c["name"]: c["target_logit"] for c in dla_by_split[split_name]["components"]}
                dla_vals = [dla_map.get(lbl, np.nan) for lbl in labels]
                ax_abl.scatter(
                    x,
                    dla_vals,
                    color="#f6ad55",
                    edgecolor="#7b341e",
                    s=55,
                    marker="D",
                    zorder=5,
                    label="Direct DLA Contribution",
                )

            ax_abl.axhline(0.0, color="#2d3748", linewidth=0.8)
            ax_abl.set_xticks(x)
            ax_abl.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5)
            ax_abl.set_ylabel("Centered Target Logit")
            ax_abl.set_title(
                f"Necessity ({abl['mode']}-ablation) — {split_name}\n"
                f"baseline acc={abl['baseline_acc']*100:.1f}%, logit={abl['baseline_logit']:+.2f}"
            )
            ax_abl.legend(framealpha=0.9, fontsize=8.0)
            _style_ax(ax_abl)
        else:
            ax_abl.set_visible(False)

        # Panel B: Activation Patching Logit Recovery (Sufficiency)
        ax_pat = axes[row, 1]
        pat = patching_by_split.get(split_name)
        if pat and pat.get("results"):
            items = pat["results"]
            labels = [it["label"] for it in items]
            rec = [it["logit_recovery"] * 100.0 for it in items]
            colors = [KIND_COLORS["attn"] if ".attn" in lbl else KIND_COLORS["mlp"] for lbl in labels]
            x = np.arange(len(labels))
            ax_pat.bar(x, rec, color=colors, edgecolor="#1a202c", linewidth=0.5, alpha=0.85)
            ax_pat.axhline(0.0, color="#2d3748", linewidth=0.8)
            ax_pat.axhline(100.0, color="#718096", linestyle="--", linewidth=0.9)
            ax_pat.set_xticks(x)
            ax_pat.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5)
            ax_pat.set_ylabel("Logit Recovery (%)")
            ax_pat.set_title(
                f"Sufficiency (activation patching) — {split_name}\n"
                f"clean={pat['clean_logit']:+.2f}, corrupt={pat['corrupt_logit']:+.2f}"
            )
            _style_ax(ax_pat)
        else:
            ax_pat.set_visible(False)

    fig.suptitle("Causal Interventions (Necessity vs. Sufficiency)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_embedding_geometry(results: Dict[str, Any]) -> Optional[plt.Figure]:
    """Plot cosine similarity distributions (bidir/unidir/random) and signed vs. |cos| NN recall."""
    geom: Dict[str, Any] = results.get("embedding_geometry") or {}
    if not geom or "distributions" not in geom:
        return None

    dists = geom["distributions"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4), dpi=150, gridspec_kw={"width_ratios": [1.5, 1.0]})

    # Panel A: Cosine distributions over [-1, 1]
    ax = axes[0]
    bins = np.linspace(-1.0, 1.0, 41)
    ax.hist(dists["random_cos"], bins=bins, density=True, alpha=0.35, color="#718096", label=f"Random (μ={geom['random_cos_mean']:+.2f})")
    ax.hist(dists["bidir_cos"], bins=bins, density=True, alpha=0.50, color="#2b6cb0", label=f"Bidir pairs (μ={geom['bidir_cos_mean']:+.2f})")
    ax.hist(dists["unidir_cos"], bins=bins, density=True, alpha=0.55, color="#c53030", label=f"Unidir pairs (μ={geom['unidir_cos_mean']:+.2f})")
    ax.axvline(0.0, color="#2d3748", linestyle="--", linewidth=0.9)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xlabel("Cosine Similarity cos(wte[a], wte[b])")
    ax.set_ylabel("Density")
    ax.set_title("A. Paired vs. Random Embedding Cosine Distribution")
    ax.legend(framealpha=0.9, fontsize=8.5)
    _style_ax(ax)

    # Panel B: Signed (+cos) vs. Unsigned (|cos|) Zero-Layer Nearest-Neighbor Recall
    ax = axes[1]
    metrics_labels = ["Signed (+cos)\nTop-1", "Signed (+cos)\nTop-5", "Unsigned (|cos|)\nTop-1", "Unsigned (|cos|)\nTop-5"]
    vals = [
        geom["nn_signed_top1"] * 100.0,
        geom["nn_signed_top5"] * 100.0,
        geom["nn_abs_top1"] * 100.0,
        geom["nn_abs_top5"] * 100.0,
    ]
    colors = ["#4299e1", "#90cdf4", "#dd6b20", "#fbd38d"]
    x = np.arange(len(metrics_labels))
    bars = ax.bar(x, vals, color=colors, edgecolor="#1a202c", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels, fontsize=8.5)
    ax.set_ylabel("Zero-Layer wte Recall (%)")
    ax.set_title("B. Zero-Layer Embedding NN Recall\n(Unsigned |cos| catches antipodal e_a ≈ -e_b)")
    _style_ax(ax)

    fig.suptitle("Embedding Geometry Audit", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_weight_spectra(results: Dict[str, Any]) -> Optional[plt.Figure]:
    """Plot log-scale singular value decay curves grouped by semantic parameter role."""
    spectra: Dict[str, Any] = results.get("weight_spectra") or {}
    matrices: List[Dict[str, Any]] = spectra.get("matrices") or []
    if not matrices:
        return None

    fig_h = max(4.6, min(14.0, 0.22 * len(matrices)))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, fig_h), dpi=150, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Normalized singular value curves grouped by role
    ax = axes[0]
    by_role: Dict[str, List[Dict[str, Any]]] = {}
    for m in matrices:
        by_role.setdefault(m["role"], []).append(m)

    for role, items in sorted(by_role.items()):
        color = ROLE_COLORS.get(role, "#4a5568")
        mean_erank = float(np.mean([it["erank"] for it in items]))
        mean_ratio = float(np.mean([it["erank_ratio"] for it in items]))
        for idx, it in enumerate(items):
            sv = np.array(it["singular_values"], dtype=np.float64)
            if sv.size == 0 or sv[0] <= 0:
                continue
            sv_norm = np.maximum(sv / sv[0], 1e-6)
            xs = np.linspace(0.0, 1.0, sv.size)
            label = f"{role} (erank={mean_erank:.0f}, {mean_ratio*100:.0f}%)" if idx == 0 else None
            ax.plot(xs, sv_norm, color=color, alpha=0.75 if idx == 0 else 0.35, linewidth=1.6, label=label)

    ax.set_yscale("log")
    ax.set_xlabel("Normalized Singular Value Index (k / rank)")
    ax.set_ylabel("Normalized Singular Value (σ_k / σ_1)")
    ax.set_title("A. Singular Value Decay by Parameter Role")
    ax.legend(framealpha=0.9, fontsize=8.0)
    _style_ax(ax)

    # Panel B: Effective Rank Ratio per Weight Matrix
    ax = axes[1]
    short_names = [m["name"].replace("blocks.", "L").replace(".weight", "") for m in matrices]
    erank_pcts = [m["erank_ratio"] * 100.0 for m in matrices]
    colors = [ROLE_COLORS.get(m["role"], "#4a5568") for m in matrices]
    y = np.arange(len(short_names))
    ax.barh(y, erank_pcts, color=colors, edgecolor="#1a202c", linewidth=0.4, alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels(short_names, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Effective Rank (% of max rank)")
    ax.set_title("B. Effective Rank Utilization per Matrix")
    _style_ax(ax)

    fig.suptitle("Weight Singular Value Spectra", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


PLOT_REGISTRY: Dict[str, PlotFn] = {
    "01_training_dynamics": plot_training_dynamics,
    "02_direct_logit_attribution": plot_direct_logit_attribution,
    "03_logit_lens": plot_logit_lens,
    "04_causal_interventions": plot_causal_interventions,
    "05_embedding_geometry": plot_embedding_geometry,
    "06_weight_spectra": plot_weight_spectra,
}


def generate_diagnostic_report(
    results: Dict[str, Any],
    out_dir: str | Path,
    registry: Optional[Dict[str, PlotFn]] = None,
    fmt: str = "png",
) -> Dict[str, Path]:
    """Render all applicable plots in ``registry`` into ``out_dir`` and return saved file paths."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    active_registry = registry if registry is not None else PLOT_REGISTRY

    saved: Dict[str, Path] = {}
    for plot_name, plot_fn in active_registry.items():
        fig = plot_fn(results)
        if fig is None:
            continue
        file_path = out_path / f"{plot_name}.{fmt}"
        fig.savefig(file_path, bbox_inches="tight")
        plt.close(fig)
        saved[plot_name] = file_path
    return saved
