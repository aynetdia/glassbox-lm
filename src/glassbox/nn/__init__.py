"""Core composable Transformer building blocks."""

from .attention import CausalSelfAttention, build_attention
from .hooks import HookPoint, iter_hook_points, register_hook_handles
from .mlp import HybridMLP, StandardMLP, SwiGLUMLP, TiedSymMLP, ZeroMLP, build_mlp
from .norms import RMSNorm, build_norm
from .pos_encoding import ALiBiBias, LearnedAbsolutePE, RelativePositionBias, RotaryEmbedding, apply_rotary_emb
from .residual import MHCResidual, StandardResidual, sinkhorn_knopp
from .transformer import CausalLM, TransformerBlock

__all__ = [
    "ALiBiBias",
    "CausalLM",
    "CausalSelfAttention",
    "HookPoint",
    "HybridMLP",
    "LearnedAbsolutePE",
    "MHCResidual",
    "RMSNorm",
    "RelativePositionBias",
    "RotaryEmbedding",
    "StandardMLP",
    "StandardResidual",
    "SwiGLUMLP",
    "TiedSymMLP",
    "TransformerBlock",
    "ZeroMLP",
    "apply_rotary_emb",
    "build_attention",
    "build_mlp",
    "build_norm",
    "iter_hook_points",
    "register_hook_handles",
    "sinkhorn_knopp",
]
