"""Composable TransformerBlock and CausalLM with semantic parameter-role tagging."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..config import LayerConfig, ModelConfig, ResidualConfig
from .attention import CausalSelfAttention, build_attention
from .hooks import iter_hook_points
from .mlp import StandardMLP, SwiGLUMLP, TiedSymMLP, ZeroMLP, build_mlp
from .norms import RMSNorm, build_norm
from .pos_encoding import ALiBiBias, LearnedAbsolutePE, RelativePositionBias, RotaryEmbedding
from .residual import MHCResidual, StandardResidual


class TransformerBlock(nn.Module):
    """Single composable Transformer layer (Attention + optional MLP + Standard or mHC residual)."""

    def __init__(
        self,
        d_model: int,
        layer_cfg: LayerConfig,
        residual_cfg: ResidualConfig,
        total_layers: int = 1,
        init_std: float = 0.02,
    ):
        super().__init__()
        self.d_model = d_model
        self.layer_cfg = layer_cfg
        self.residual_cfg = residual_cfg

        self.attn = build_attention(
            d_model=d_model,
            cfg=layer_cfg.attention,
            total_layers=total_layers,
            init_std=init_std,
        )
        self.mlp = build_mlp(
            d_model=d_model,
            cfg=layer_cfg.mlp,
            total_layers=total_layers,
            init_std=init_std,
        )
        self.has_mlp = not isinstance(self.mlp, ZeroMLP)

        if residual_cfg.kind == "standard":
            self.attn_res: nn.Module = StandardResidual(
                d_model=d_model, norm_kind=layer_cfg.norm, norm_eps=layer_cfg.norm_eps
            )
            self.mlp_res: Optional[nn.Module] = (
                StandardResidual(
                    d_model=d_model, norm_kind=layer_cfg.norm, norm_eps=layer_cfg.norm_eps
                )
                if self.has_mlp
                else None
            )
        elif residual_cfg.kind == "mhc":
            self.attn_res = MHCResidual(
                d_model=d_model,
                cfg=residual_cfg,
                norm_kind=layer_cfg.norm,
                norm_eps=layer_cfg.norm_eps,
            )
            self.mlp_res = (
                MHCResidual(
                    d_model=d_model,
                    cfg=residual_cfg,
                    norm_kind=layer_cfg.norm,
                    norm_eps=layer_cfg.norm_eps,
                )
                if self.has_mlp
                else None
            )
        else:
            raise ValueError(f"Unknown residual kind: {residual_cfg.kind!r}")

    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[RotaryEmbedding] = None,
        score_bias: Optional[ALiBiBias | RelativePositionBias] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.attn_res(
            x,
            lambda h: self.attn(h, rope=rope, score_bias=score_bias, attn_mask=attn_mask),
        )
        if self.mlp_res is not None:
            x = self.mlp_res(x, self.mlp)
        return x


class CausalLM(nn.Module):
    """Flexible, inspectable decoder-only Transformer Language Model.

    Returns raw next-token logits ``[B, T, vocab_size]`` from ``forward()``.
    Loss computation, training diagnostics, and causal interventions live outside
    the model so ``forward()`` stays minimal and task-agnostic.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.vocab_size is None:
            raise ValueError(
                "ModelConfig.vocab_size must be set (or resolved from the dataset) before building CausalLM."
            )
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.vocab_size = cfg.vocab_size
        self.n_layers = cfg.n_layers
        self.is_mhc = cfg.residual.kind == "mhc"
        self.num_streams = cfg.residual.num_streams if self.is_mhc else 1

        # Token & optional absolute positional embeddings
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.wte.weight, mean=0.0, std=cfg.init_std)

        self.wpe: Optional[LearnedAbsolutePE] = (
            LearnedAbsolutePE(cfg.max_seq_len, cfg.d_model, init_std=cfg.init_std)
            if cfg.pos_encoding == "absolute"
            else None
        )
        self.embed_drop = nn.Dropout(cfg.embed_dropout)

        from .hooks import HookPoint

        self.hook_embed = HookPoint("embed")

        # Build per-layer blocks using resolved LayerConfigs (supports heterogeneous layers)
        layer_configs = [cfg.get_layer_config(i) for i in range(cfg.n_layers)]
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=cfg.d_model,
                    layer_cfg=lcfg,
                    residual_cfg=cfg.residual,
                    total_layers=cfg.n_layers,
                    init_std=cfg.init_std,
                )
                for lcfg in layer_configs
            ]
        )

        # Shared RoPE / ALiBi / RelativePositionBias tables keyed by head_dim or n_heads
        self.rope_tables = nn.ModuleDict()
        self.score_bias_tables = nn.ModuleDict()
        if cfg.pos_encoding == "rope":
            for lcfg in layer_configs:
                head_dim = cfg.d_model // lcfg.attention.n_heads
                key = str(head_dim)
                if key not in self.rope_tables:
                    self.rope_tables[key] = RotaryEmbedding(
                        head_dim=head_dim,
                        max_seq_len=cfg.max_seq_len,
                        theta=cfg.rope_theta,
                    )
        elif cfg.pos_encoding == "alibi":
            for lcfg in layer_configs:
                key = str(lcfg.attention.n_heads)
                if key not in self.score_bias_tables:
                    self.score_bias_tables[key] = ALiBiBias(n_heads=lcfg.attention.n_heads)
        elif cfg.pos_encoding == "relative":
            for lcfg in layer_configs:
                key = str(lcfg.attention.n_heads)
                if key not in self.score_bias_tables:
                    self.score_bias_tables[key] = RelativePositionBias(
                        n_heads=lcfg.attention.n_heads,
                        max_distance=cfg.relative_max_distance,
                    )
        elif cfg.pos_encoding not in ("nope", "absolute"):
            raise ValueError(f"Unknown pos_encoding: {cfg.pos_encoding!r}")

        # Final normalization (inherits default_layer.norm unless explicitly overridden) & lm_head
        self.hook_resid_final = HookPoint("resid_final")
        self.ln_f = build_norm(cfg.resolved_final_norm(), cfg.d_model, eps=cfg.final_norm_eps)
        self.hook_ln_f_out = HookPoint("ln_f_out")

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.wte.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=cfg.init_std)

        if cfg.freeze_embeddings:
            self.wte.weight.requires_grad = False
            if self.wpe is not None:
                self.wpe.weight.weight.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute next-token logits ``[B, T, vocab_size]`` for token ids ``[B, T]``."""
        _, seq_len = input_ids.shape
        x = self.wte(input_ids)
        if self.wpe is not None:
            x = x + self.wpe(seq_len, device=input_ids.device)
        x = self.embed_drop(x)
        x = self.hook_embed(x)  # [B, T, d_model]

        if self.is_mhc:
            # Expand single embedding stream into n identical parallel streams [B, T, n, d]
            x = x.unsqueeze(2).expand(-1, -1, self.num_streams, -1).contiguous()

        for block in self.blocks:
            n_heads = block.layer_cfg.attention.n_heads
            head_dim = self.d_model // n_heads
            rope = self.rope_tables[str(head_dim)] if str(head_dim) in self.rope_tables else None
            score_bias = (
                self.score_bias_tables[str(n_heads)]
                if str(n_heads) in self.score_bias_tables
                else None
            )
            x = block(x, rope=rope, score_bias=score_bias, attn_mask=attn_mask)

        if self.is_mhc:
            # Collapse n parallel streams back to [B, T, d_model] by uniform average
            x = x.mean(dim=2)

        x = self.hook_resid_final(x)
        x = self.hook_ln_f_out(self.ln_f(x))
        return self.lm_head(x)

    def hook_point_names(self) -> List[str]:
        """Return all registered ``HookPoint`` names in forward order."""
        return [name for name, _ in iter_hook_points(self)]

    def parameter_roles(self, trainable_only: bool = True) -> List[Tuple[str, nn.Parameter, str]]:
        """Assign every deduplicated parameter a semantic role by module structure.

        Roles:
            ``embed``, ``pos_embed``, ``lm_head``, ``attn_qk``, ``attn_ov``,
            ``mlp_sym``, ``mlp_asym``, ``mhc``, ``norm_1d``.
        """
        role_by_id: Dict[int, str] = {}

        def _tag(param: Optional[nn.Parameter], role: str) -> None:
            if param is not None and id(param) not in role_by_id:
                role_by_id[id(param)] = role

        _tag(self.wte.weight, "embed")
        if self.wpe is not None:
            _tag(self.wpe.weight.weight, "pos_embed")
        _tag(self.lm_head.weight, "lm_head")

        for module in self.modules():
            if isinstance(module, RelativePositionBias):
                _tag(module.bias_table.weight, "pos_embed")
            elif isinstance(module, (RMSNorm, nn.LayerNorm)):
                for p in module.parameters(recurse=False):
                    _tag(p, "norm_1d")
            elif isinstance(module, CausalSelfAttention):
                for proj in (module.q_proj, module.k_proj):
                    _tag(proj.weight, "attn_qk")
                    _tag(proj.bias, "norm_1d")
                _tag(module.v_proj.weight, "attn_ov")
                _tag(module.v_proj.bias, "norm_1d")
                if module.o_proj is not None:
                    _tag(module.o_proj.weight, "attn_ov")
                    _tag(module.o_proj.bias, "norm_1d")
            elif isinstance(module, TiedSymMLP):
                _tag(module.weight, "mlp_sym")
                _tag(module.bias_up, "norm_1d")
                _tag(module.bias_down, "norm_1d")
            elif isinstance(module, StandardMLP):
                _tag(module.w_up.weight, "mlp_asym")
                _tag(module.w_down.weight, "mlp_asym")
                _tag(module.w_up.bias, "norm_1d")
                _tag(module.w_down.bias, "norm_1d")
            elif isinstance(module, SwiGLUMLP):
                _tag(module.w_gate.weight, "mlp_asym")
                _tag(module.w_up.weight, "mlp_asym")
                _tag(module.w_down.weight, "mlp_asym")
                _tag(module.w_gate.bias, "norm_1d")
                _tag(module.w_up.bias, "norm_1d")
                _tag(module.w_down.bias, "norm_1d")
            elif isinstance(module, MHCResidual):
                for p in (module.b_pre, module.b_post, module.b_res):
                    _tag(p, "mhc")
                if module.dynamic:
                    for p in (
                        module.phi_pre.weight,
                        module.phi_post.weight,
                        module.phi_res.weight,
                        module.alpha_pre,
                        module.alpha_post,
                        module.alpha_res,
                    ):
                        _tag(p, "mhc")

        seen: set[int] = set()
        results: List[Tuple[str, nn.Parameter, str]] = []
        for name, param in self.named_parameters():
            if id(param) in seen:
                continue
            seen.add(id(param))
            if trainable_only and not param.requires_grad:
                continue
            role = role_by_id.get(id(param), "norm_1d" if param.ndim <= 1 else "other")
            results.append((name, param, role))
        return results

    def summary(self) -> Dict[str, object]:
        """Return a concise parameter & architecture summary dictionary."""
        all_roles = self.parameter_roles(trainable_only=False)
        trainable_roles = self.parameter_roles(trainable_only=True)
        by_role: Dict[str, int] = {}
        for _, p, role in trainable_roles:
            by_role[role] = by_role.get(role, 0) + p.numel()
        return {
            "total_params": sum(p.numel() for _, p, _ in all_roles),
            "trainable_params": sum(p.numel() for _, p, _ in trainable_roles),
            "trainable_by_role": by_role,
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "pos_encoding": self.cfg.pos_encoding,
            "residual": self.cfg.residual.kind,
            "num_streams": self.num_streams,
            "tie_word_embeddings": self.cfg.tie_word_embeddings,
            "n_hook_points": len(self.hook_point_names()),
        }
