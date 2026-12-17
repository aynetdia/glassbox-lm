"""Unit tests for configuration serialization and composable Transformer modules."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from glassbox.config import (
    AttentionConfig,
    ExperimentConfig,
    LayerConfig,
    MLPConfig,
    ModelConfig,
    OptimConfig,
    ResidualConfig,
)
from glassbox.nn import CausalLM, register_hook_handles, sinkhorn_knopp


class TestConfigSerialization(unittest.TestCase):
    def test_yaml_roundtrip_with_layer_overrides(self):
        cfg = ExperimentConfig(
            name="roundtrip_test",
            model=ModelConfig(
                vocab_size=100,
                d_model=64,
                n_layers=3,
                pos_encoding="relative",
                residual=ResidualConfig(kind="mhc", num_streams=4),
                default_layer=LayerConfig(
                    norm="layernorm",
                    attention=AttentionConfig(kind="gqa", n_heads=4, n_kv_heads=2),
                    mlp=MLPConfig(kind="standard", activation="gelu"),
                ),
                layer_overrides={
                    0: {"mlp": {"kind": "tied", "activation": "relu", "match_tied_params": True}},
                    2: {"mlp": {"kind": "hybrid", "asym_width_ratio": 0.25}},
                },
            ),
            optim=OptimConfig(
                name="muon",
                lr=5e-4,
                matrix_lr=0.03,
                role_weight_decay={"attn_ov": 0.5},
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "exp.yaml"
            cfg.to_yaml(p)
            loaded = ExperimentConfig.from_yaml(p)

        self.assertEqual(loaded.name, "roundtrip_test")
        self.assertEqual(loaded.model.resolved_final_norm(), "layernorm")
        self.assertEqual(loaded.model.residual.kind, "mhc")
        self.assertEqual(loaded.model.get_layer_config(0).mlp.kind, "tied")
        self.assertEqual(loaded.model.get_layer_config(1).mlp.kind, "standard")
        self.assertEqual(loaded.model.get_layer_config(2).mlp.kind, "hybrid")
        self.assertAlmostEqual(loaded.optim.matrix_lr, 0.03)
        self.assertAlmostEqual(loaded.optim.lr, 5e-4)


class TestCausalityAndPositionalEncodings(unittest.TestCase):
    def _assert_causal(self, model: CausalLM, seq_len: int = 8):
        model.eval()
        torch.manual_seed(0)
        x1 = torch.randint(0, model.vocab_size, (2, seq_len))
        x2 = x1.clone()
        # Perturb only the last two tokens; earlier logits must remain strictly identical
        x2[:, -2:] = (x2[:, -2:] + 1) % model.vocab_size
        with torch.no_grad():
            y1 = model(x1)
            y2 = model(x2)
        self.assertEqual(y1.shape, (2, seq_len, model.vocab_size))
        max_diff = (y1[:, :-2, :] - y2[:, :-2, :]).abs().max().item()
        self.assertLess(max_diff, 1e-5, f"Causality violated: max_diff={max_diff}")

    def test_all_pos_encodings_and_attention_variants_are_causal(self):
        configs = [
            ("nope", AttentionConfig(kind="mha", n_heads=4)),
            ("absolute", AttentionConfig(kind="mqa", n_heads=4)),
            ("relative", AttentionConfig(kind="gqa", n_heads=4, n_kv_heads=2)),
            ("rope", AttentionConfig(kind="gqa", n_heads=4, n_kv_heads=2)),
            ("alibi", AttentionConfig(kind="mha", n_heads=6)),  # non-power-of-2 heads
        ]
        for pe, attn_cfg in configs:
            with self.subTest(pe=pe, attn=attn_cfg.kind):
                d_model = 48 if attn_cfg.n_heads == 6 else 32
                mcfg = ModelConfig(
                    vocab_size=50,
                    d_model=d_model,
                    n_layers=2,
                    max_seq_len=16,
                    pos_encoding=pe,
                    default_layer=LayerConfig(attention=attn_cfg),
                )
                model = CausalLM(mcfg)
                # Give relative bias table non-zero weights so we test its causal mask too
                if pe == "relative":
                    for tbl in model.score_bias_tables.values():
                        torch.nn.init.normal_(tbl.bias_table.weight, std=0.5)
                self._assert_causal(model)


class TestAttentionOVModes(unittest.TestCase):
    def test_frozen_ov_receives_no_gradients(self):
        mcfg = ModelConfig(
            vocab_size=32,
            d_model=32,
            n_layers=1,
            pos_encoding="rope",
            default_layer=LayerConfig(attention=AttentionConfig(kind="mha", n_heads=4, ov_mode="frozen")),
        )
        model = CausalLM(mcfg)
        x = torch.randint(0, 32, (2, 6))
        loss = model(x).pow(2).mean()
        loss.backward()
        attn = model.blocks[0].attn
        self.assertIsNone(attn.v_proj.weight.grad)
        self.assertIsNone(attn.o_proj.weight.grad)
        self.assertIsNotNone(attn.q_proj.weight.grad)
        self.assertIsNotNone(attn.k_proj.weight.grad)

    def test_tied_ov_uses_symmetric_weight_map(self):
        mcfg = ModelConfig(
            vocab_size=32,
            d_model=32,
            n_layers=1,
            pos_encoding="nope",
            default_layer=LayerConfig(attention=AttentionConfig(kind="mha", n_heads=4, ov_mode="tied")),
        )
        model = CausalLM(mcfg)
        attn = model.blocks[0].attn
        self.assertIsNone(attn.o_proj)
        ov_eff = attn.v_proj.weight.t() @ attn.v_proj.weight
        self.assertTrue(torch.allclose(ov_eff, ov_eff.t(), atol=1e-6))


class TestMLPVariants(unittest.TestCase):
    def test_all_mlp_variants_forward_backward(self):
        variants = [
            MLPConfig(kind="none"),
            MLPConfig(kind="standard", activation="gelu"),
            MLPConfig(kind="swiglu"),
            MLPConfig(kind="tied", activation="relu", match_tied_params=True),
            MLPConfig(kind="hybrid", asym_width_ratio=0.25),
        ]
        for mlp_cfg in variants:
            with self.subTest(mlp=mlp_cfg.kind):
                mcfg = ModelConfig(
                    vocab_size=40,
                    d_model=32,
                    n_layers=2,
                    pos_encoding="rope",
                    default_layer=LayerConfig(
                        attention=AttentionConfig(kind="mha", n_heads=4),
                        mlp=mlp_cfg,
                    ),
                )
                model = CausalLM(mcfg)
                x = torch.randint(0, 40, (2, 5))
                logits = model(x)
                self.assertEqual(logits.shape, (2, 5, 40))
                logits.pow(2).mean().backward()

    def test_tied_mlp_match_params_equals_standard_mlp(self):
        m_std = CausalLM(
            ModelConfig(
                vocab_size=40,
                d_model=32,
                n_layers=1,
                default_layer=LayerConfig(
                    attention=AttentionConfig(n_heads=4),
                    mlp=MLPConfig(kind="standard"),
                ),
            )
        )
        m_tied = CausalLM(
            ModelConfig(
                vocab_size=40,
                d_model=32,
                n_layers=1,
                default_layer=LayerConfig(
                    attention=AttentionConfig(n_heads=4),
                    mlp=MLPConfig(kind="tied", match_tied_params=True),
                ),
            )
        )
        p_std = sum(p.numel() for p in m_std.blocks[0].mlp.parameters())
        p_tied = sum(p.numel() for p in m_tied.blocks[0].mlp.parameters())
        self.assertEqual(p_std, p_tied)

    def test_tied_mlp_step0_rms_matches_across_widths(self):
        """Verify fourth-root width scaling keeps step-0 output norm stable when doubling d_ff."""
        torch.manual_seed(0)
        x = torch.randn(32, 8, 128)
        m1 = CausalLM(
            ModelConfig(
                vocab_size=20,
                d_model=128,
                n_layers=4,
                default_layer=LayerConfig(
                    attention=AttentionConfig(n_heads=4),
                    mlp=MLPConfig(kind="tied", activation="relu", match_tied_params=False),
                ),
            )
        ).blocks[0].mlp
        m2 = CausalLM(
            ModelConfig(
                vocab_size=20,
                d_model=128,
                n_layers=4,
                default_layer=LayerConfig(
                    attention=AttentionConfig(n_heads=4),
                    mlp=MLPConfig(kind="tied", activation="relu", match_tied_params=True),
                ),
            )
        ).blocks[0].mlp
        with torch.no_grad():
            rms1 = m1(x).pow(2).mean().sqrt().item()
            rms2 = m2(x).pow(2).mean().sqrt().item()
        ratio = rms2 / rms1
        self.assertGreater(ratio, 0.75)
        self.assertLess(ratio, 1.35)


class TestMHCResidual(unittest.TestCase):
    def test_sinkhorn_knopp_is_doubly_stochastic_and_bounded_spectral_norm(self):
        torch.manual_seed(7)
        logits = torch.randn(4, 6, 4, 4) * 2.0
        ds = sinkhorn_knopp(logits, iters=30)
        self.assertTrue((ds >= 0).all())
        self.assertTrue(torch.allclose(ds.sum(dim=-1), torch.ones(4, 6, 4), atol=1e-4))
        self.assertTrue(torch.allclose(ds.sum(dim=-2), torch.ones(4, 6, 4), atol=1e-4))
        sv_max = torch.linalg.svdvals(ds).max().item()
        self.assertLessEqual(sv_max, 1.0 + 1e-4)

    def test_mhc_causal_and_backprop(self):
        for dynamic in (True, False):
            with self.subTest(dynamic=dynamic):
                mcfg = ModelConfig(
                    vocab_size=40,
                    d_model=32,
                    n_layers=2,
                    pos_encoding="rope",
                    residual=ResidualConfig(kind="mhc", num_streams=4, dynamic=dynamic),
                    default_layer=LayerConfig(attention=AttentionConfig(n_heads=4)),
                )
                model = CausalLM(mcfg)
                model.eval()
                x1 = torch.randint(0, 40, (2, 7))
                x2 = x1.clone()
                x2[:, -1] = (x2[:, -1] + 1) % 40
                y1, y2 = model(x1), model(x2)
                self.assertLess((y1[:, :-1, :] - y2[:, :-1, :]).abs().max().item(), 1e-5)

                model.train()
                loss = model(x1).pow(2).mean()
                loss.backward()
                self.assertIsNotNone(model.blocks[0].attn_res.b_res.grad)


class TestHooksAndParameterRoles(unittest.TestCase):
    def test_hook_capture_and_zero_ablation_intervention(self):
        torch.manual_seed(123)
        mcfg = ModelConfig(
            vocab_size=40,
            d_model=32,
            n_layers=2,
            pos_encoding="rope",
            default_layer=LayerConfig(attention=AttentionConfig(kind="mha", n_heads=4)),
        )
        model = CausalLM(mcfg)
        model.eval()
        x = torch.randint(0, 40, (2, 6))

        captured = {}
        handles = register_hook_handles(
            model,
            {
                "blocks.0.attn.hook_attn_probs": lambda t, n: captured.__setitem__(n, t.detach().clone()),
                "blocks.0.mlp.hook_out": lambda t, n: captured.__setitem__(n, t.detach().clone()),
            },
        )
        try:
            clean_logits = model(x)
        finally:
            for h in handles:
                h.remove()

        probs = captured["blocks.0.attn.hook_attn_probs"]
        self.assertEqual(probs.shape, (2, 4, 6, 6))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(2, 4, 6), atol=1e-5))
        upper = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
        self.assertEqual(probs[:, :, upper].abs().max().item(), 0.0)

        ablate_handles = register_hook_handles(
            model,
            {"blocks.0.mlp.hook_out": lambda t, _n: torch.zeros_like(t)},
        )
        try:
            ablated_logits = model(x)
        finally:
            for h in ablate_handles:
                h.remove()

        diff = (clean_logits - ablated_logits).abs().max().item()
        self.assertGreater(diff, 1e-4, "Zero-ablating Layer 0 MLP should change output logits.")

    def test_parameter_roles_deduplication_and_freezing(self):
        m_tied = CausalLM(
            ModelConfig(
                vocab_size=40,
                d_model=32,
                n_layers=2,
                pos_encoding="relative",
                tie_word_embeddings=True,
                residual=ResidualConfig(kind="mhc", num_streams=4),
                default_layer=LayerConfig(attention=AttentionConfig(n_heads=4)),
                layer_overrides={0: {"mlp": {"kind": "tied"}}},
            )
        )
        roles = {role for _, _, role in m_tied.parameter_roles(trainable_only=False)}
        self.assertIn("embed", roles)
        self.assertIn("pos_embed", roles)  # RelativePositionBias table
        self.assertNotIn("lm_head", roles)  # Deduplicated into 'embed' when tied
        self.assertIn("attn_qk", roles)
        self.assertIn("attn_ov", roles)
        self.assertIn("mlp_sym", roles)
        self.assertIn("mlp_asym", roles)
        self.assertIn("mhc", roles)
        self.assertIn("norm_1d", roles)

        m_frozen = CausalLM(
            ModelConfig(
                vocab_size=40,
                d_model=32,
                n_layers=1,
                tie_word_embeddings=False,
                freeze_embeddings=True,
                default_layer=LayerConfig(attention=AttentionConfig(n_heads=4)),
            )
        )
        trainable_roles = {role for _, _, role in m_frozen.parameter_roles(trainable_only=True)}
        self.assertNotIn("embed", trainable_roles)
        self.assertIn("lm_head", trainable_roles)


if __name__ == "__main__":
    unittest.main()
