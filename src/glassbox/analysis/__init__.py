"""Hook-based mechanistic interpretability, geometry audits, and visual diagnostics."""

from .attribution import compute_direct_logit_attribution
from .geometry import compute_embedding_geometry, compute_weight_spectra
from .interventions import default_sublayer_hooks, run_activation_patching, run_sublayer_ablation
from .report import make_periodic_dla_callback, run_full_analysis
from .trace import run_with_cache, run_with_hooks
from .viz import PLOT_REGISTRY, generate_diagnostic_report

__all__ = [
    "PLOT_REGISTRY",
    "compute_direct_logit_attribution",
    "compute_embedding_geometry",
    "compute_weight_spectra",
    "default_sublayer_hooks",
    "generate_diagnostic_report",
    "make_periodic_dla_callback",
    "run_activation_patching",
    "run_full_analysis",
    "run_sublayer_ablation",
    "run_with_cache",
    "run_with_hooks",
]
