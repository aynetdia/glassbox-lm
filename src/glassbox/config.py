"""Typed dataclass + YAML configuration schema for glassbox-lm.

Every experiment is specified by an ``ExperimentConfig`` that serializes cleanly
to and from YAML for reproducible, diffable experiment tracking.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

import yaml

NormKind = Literal["layernorm", "rmsnorm"]
PosEncodingKind = Literal["nope", "absolute", "relative", "rope", "alibi"]
AttentionKind = Literal["mha", "mqa", "gqa"]
AttentionOVMode = Literal["standard", "tied", "frozen"]
MLPKind = Literal["standard", "swiglu", "tied", "hybrid", "none"]
ActivationKind = Literal["gelu", "relu", "silu"]
ResidualKind = Literal["standard", "mhc"]
OptimizerKind = Literal["sgd", "adamw", "muon", "scion"]


@dataclass
class AttentionConfig:
    """Configuration for a single layer's causal attention sublayer."""

    kind: AttentionKind = "mha"
    n_heads: int = 8
    # Defaults: n_heads for mha, 1 for mqa, explicit divisor of n_heads for gqa
    n_kv_heads: Optional[int] = None
    bias: bool = False
    dropout: float = 0.0
    # 'standard': independent V/O; 'tied': W_O = W_V^T (symmetric OV); 'frozen': freeze V and O
    ov_mode: AttentionOVMode = "standard"

    def resolved_kv_heads(self) -> int:
        if self.kind == "mha":
            return self.n_heads
        if self.kind == "mqa":
            return 1
        if self.kind == "gqa":
            if self.n_kv_heads is None:
                raise ValueError("AttentionConfig(kind='gqa') requires an explicit n_kv_heads.")
            if self.n_heads % self.n_kv_heads != 0:
                raise ValueError(
                    f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})."
                )
            return self.n_kv_heads
        raise ValueError(f"Unknown attention kind: {self.kind!r}")


@dataclass
class MLPConfig:
    """Configuration for a single layer's feed-forward (MLP) sublayer."""

    kind: MLPKind = "standard"
    d_ff: Optional[int] = None  # Defaults to 4 * d_model
    activation: ActivationKind = "gelu"
    bias: bool = False
    dropout: float = 0.0
    # When kind='tied' and d_ff is None, double d_ff so parameter count matches StandardMLP
    match_tied_params: bool = False
    # Used only when kind='hybrid': fraction of total d_ff allocated to the asymmetric branch
    asym_width_ratio: float = 0.5


@dataclass
class ResidualConfig:
    """Residual stream connection configuration (standard Pre-LN or mHC)."""

    kind: ResidualKind = "standard"
    num_streams: int = 4  # Number of parallel streams n for mHC (ignored for standard)
    sinkhorn_iters: int = 20  # Sinkhorn-Knopp iterations projecting H_res onto Birkhoff polytope
    dynamic: bool = True  # Input-conditioned dynamic + static mappings (DeepSeek mHC) vs static-only
    init_alpha: float = 0.01  # Initial scale for dynamic mapping projections
    post_scale: float = 2.0  # Upper bound on H_post = post_scale * sigmoid(...)


@dataclass
class LayerConfig:
    """Complete architectural specification for one Transformer block."""

    attention: AttentionConfig = field(default_factory=AttentionConfig)
    mlp: MLPConfig = field(default_factory=MLPConfig)
    norm: NormKind = "rmsnorm"
    norm_eps: float = 1e-6


@dataclass
class ModelConfig:
    """Top-level Transformer language model configuration.

    - ``vocab_size`` may be left ``None`` in YAML and resolved automatically from
      the dataset/tokenizer at build time.
    - ``final_norm`` defaults to ``default_layer.norm`` when left ``None``.
    - ``layer_overrides`` customizes individual layers cleanly without monkey-patching, e.g.::

          layer_overrides={0: {"mlp": {"kind": "tied", "match_tied_params": True}}}
    """

    vocab_size: Optional[int] = None
    d_model: int = 256
    n_layers: int = 4
    max_seq_len: int = 64
    pos_encoding: PosEncodingKind = "rope"
    rope_theta: float = 10000.0
    relative_max_distance: int = 32  # Maximum clamped token offset for pos_encoding='relative'
    tie_word_embeddings: bool = True
    freeze_embeddings: bool = False
    embed_dropout: float = 0.0
    final_norm: Optional[NormKind] = None
    final_norm_eps: float = 1e-6
    init_std: float = 0.02
    residual: ResidualConfig = field(default_factory=ResidualConfig)
    default_layer: LayerConfig = field(default_factory=LayerConfig)
    layer_overrides: Dict[int, Dict[str, Any]] = field(default_factory=dict)

    def resolved_final_norm(self) -> NormKind:
        return self.final_norm if self.final_norm is not None else self.default_layer.norm

    def get_layer_config(self, layer_idx: int) -> LayerConfig:
        """Return the resolved LayerConfig for ``layer_idx`` with any overrides applied."""
        if not (0 <= layer_idx < self.n_layers):
            raise IndexError(f"layer_idx={layer_idx} out of range for n_layers={self.n_layers}")
        base = asdict(self.default_layer)
        override = self.layer_overrides.get(layer_idx)
        if override:
            _deep_update(base, override)
        return _layer_config_from_dict(base)


@dataclass
class DataConfig:
    """Dataset / synthetic relational task configuration."""

    task: Literal["reverse", "chain_graph", "chain_cot"] = "reverse"
    # Number of entity tokens (total vocab size = num_entities + 2 reserved relation tokens)
    num_entities: int = 800
    # Number of tokens per entity (word_size=1 -> single-token entities)
    word_size: int = 1
    # For task='reverse': if True, forward and reverse share one relation token (r_1 == r_2)
    symmetric_relation: bool = False
    # For task='chain_graph': number of disjoint 3-node chains (a -> b -> c)
    n_chains: int = 200
    # Fraction of pairs/chains seen in BOTH directions during training; the remaining
    # (1 - bidir_fraction) are trained forward-only and evaluated zero-shot in reverse.
    bidir_fraction: float = 0.7
    # If True, compute cross-entropy only on the target entity tokens (masking prefix with -100)
    loss_last_word_only: bool = True
    seed: int = 42


@dataclass
class OptimConfig:
    """Optimizer and per-role regularization / constraint configuration.

    Inline comments indicate which optimizer(s) use each field.
    """

    name: OptimizerKind = "adamw"
    # Shared across all optimizers
    lr: float = 1e-3  # Primary LR (AdamW/SGD), or fallback AdamW LR for 1D/embed params (Muon/Scion)
    weight_decay: float = 0.01  # Used by: adamw, sgd, muon (and aux AdamW in muon/scion)
    grad_clip: float = 1.0  # Global grad norm clip; set <= 0 to disable

    # AdamW-only (also used for aux AdamW params in Muon/Scion)
    betas: Tuple[float, float] = (0.9, 0.999)

    # Momentum optimizers: sgd, muon, scion
    momentum: float = 0.9
    nesterov: bool = False  # Used by: sgd, muon

    # Matrix LMO optimizers: muon, scion
    matrix_lr: float = 0.02  # LR for 2D weight matrices in muon/scion
    ns_steps: int = 5  # Newton-Schulz orthogonalization steps (muon, scion)

    # Scion-only (EPFL norm-constrained LMO)
    scion_radius: float = 1.0  # Spectral norm ball radius R for 2D matrices
    scion_constrained: bool = True  # True: convex contraction W = (1-lr)W - lr*R*LMO; False: unconstrained
    scion_embed_mode: Literal["adamw", "colnorm", "sign"] = "adamw"  # Embedding optimizer in scion
    scion_embed_radius: float = 1.0  # Row-norm radius when scion_embed_mode in ('colnorm', 'sign')

    # Optional per-role overrides keyed by semantic role:
    # embed, pos_embed, lm_head, attn_qk, attn_ov, mlp_sym, mlp_asym, mhc, norm_1d
    role_weight_decay: Dict[str, float] = field(default_factory=dict)  # Used by: adamw, sgd, muon
    role_radius: Dict[str, float] = field(default_factory=dict)  # Used by: scion


@dataclass
class TrainConfig:
    """Training loop and observability configuration."""

    num_epochs: int = 500
    batch_size: int = 64
    eval_every: int = 25
    log_attribution: bool = True
    run_causal_eval_at_end: bool = True
    save_checkpoints: bool = False
    output_dir: str = "runs/default"
    seed: int = 42
    wandb_project: Optional[str] = None
    wandb_run_name: Optional[str] = None


@dataclass
class ExperimentConfig:
    """Full reproducible experiment specification."""

    name: str = "experiment"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        d = deepcopy(data)
        return cls(
            name=d.get("name", "experiment"),
            model=_model_config_from_dict(d.get("model", {})),
            data=DataConfig(**d.get("data", {})),
            optim=_optim_config_from_dict(d.get("optim", {})),
            train=TrainConfig(**d.get("train", {})),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)


def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge nested dictionaries so partial layer overrides preserve sibling defaults.

    For example, overriding ``{"mlp": {"kind": "tied"}}`` updates only ``mlp.kind``
    without erasing ``mlp.activation`` or ``attention`` settings from ``base``.
    """
    for key, val in updates.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], val)
        else:
            base[key] = deepcopy(val)
    return base


def _layer_config_from_dict(d: Dict[str, Any]) -> LayerConfig:
    return LayerConfig(
        attention=AttentionConfig(**d.get("attention", {})),
        mlp=MLPConfig(**d.get("mlp", {})),
        norm=d.get("norm", "rmsnorm"),
        norm_eps=d.get("norm_eps", 1e-6),
    )


def _model_config_from_dict(d: Dict[str, Any]) -> ModelConfig:
    d = deepcopy(d)
    residual = ResidualConfig(**d.pop("residual", {}))
    default_layer = _layer_config_from_dict(d.pop("default_layer", {}))
    raw_overrides = d.pop("layer_overrides", {}) or {}
    layer_overrides = {int(k): v for k, v in raw_overrides.items()}
    return ModelConfig(
        **d,
        residual=residual,
        default_layer=default_layer,
        layer_overrides=layer_overrides,
    )


def _optim_config_from_dict(d: Dict[str, Any]) -> OptimConfig:
    d = deepcopy(d)
    if "betas" in d and isinstance(d["betas"], list):
        d["betas"] = tuple(d["betas"])
    return OptimConfig(**d)
