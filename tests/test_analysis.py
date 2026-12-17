"""Unit tests for TraceCache, exact DLA, causal interventions, geometry probes, and plots."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from glassbox import (
    AttentionConfig,
    CausalLM,
    DataConfig,
    LayerConfig,
    MLPConfig,
    ModelConfig,
    ResidualConfig,
    build_task_data,
)
from glassbox.analysis import (
    compute_direct_logit_attribution,
    compute_embedding_geometry,
    compute_weight_spectra,
    run_activation_patching,
    run_full_analysis,
    run_sublayer_ablation,
)


class TestExactDLA(unittest.TestCase):
    def _verify_dla_exact(self, mcfg: ModelConfig, label: str):
        torch.manual_seed(0)
        bundle = build_task_data(DataConfig(task="reverse", num_entities=80, word_size=1, seed=0))
        mcfg.vocab_size = bundle.vocab_size
        model = CausalLM(mcfg)
        dla = compute_direct_logit_attribution(model, bundle.splits["unidir_unseen"], device="cpu")
        err = dla["totals"]["max_reconstruction_error"]
        self.assertLess(err, 1e-4, f"DLA reconstruction error too large for {label}: {err}")
        self.assertGreater(len(dla["logit_lens"]), 1)

    def test_dla_exact_standard_layernorm_and_rmsnorm(self):
        for norm in ("layernorm", "rmsnorm"):
            with self.subTest(norm=norm):
                self._verify_dla_exact(
                    ModelConfig(
                        d_model=32,
                        n_layers=2,
                        pos_encoding="rope",
                        default_layer=LayerConfig(
                            norm=norm,
                            attention=AttentionConfig(kind="mha", n_heads=4),
                            mlp=MLPConfig(kind="hybrid", asym_width_ratio=0.5),
                        ),
                    ),
                    label=f"standard_{norm}",
                )

    def test_dla_exact_mhc_multi_stream(self):
        """Verify exact backward stream-weight propagation for dynamic 4-stream mHC."""
        for norm in ("rmsnorm", "layernorm"):
            with self.subTest(norm=norm):
                self._verify_dla_exact(
                    ModelConfig(
                        d_model=32,
                        n_layers=3,
                        pos_encoding="rope",
                        residual=ResidualConfig(kind="mhc", num_streams=4, dynamic=True, sinkhorn_iters=25),
                        default_layer=LayerConfig(
                            norm=norm,
                            attention=AttentionConfig(kind="gqa", n_heads=4, n_kv_heads=2),
                            mlp=MLPConfig(kind="tied", activation="relu"),
                        ),
                    ),
                    label=f"mhc_{norm}",
                )


class TestCausalInterventions(unittest.TestCase):
    def test_ablation_and_patching_on_sublayers(self):
        torch.manual_seed(1)
        bundle = build_task_data(DataConfig(task="reverse", num_entities=80, word_size=1, seed=1))
        model = CausalLM(
            ModelConfig(
                vocab_size=bundle.vocab_size,
                d_model=32,
                n_layers=2,
                pos_encoding="rope",
                default_layer=LayerConfig(attention=AttentionConfig(n_heads=4)),
            )
        )
        split = bundle.splits["unidir_seen"]

        for mode in ("mean", "zero"):
            abl = run_sublayer_ablation(model, split, device="cpu", mode=mode)
            self.assertEqual(abl["mode"], mode)
            self.assertEqual(len(abl["results"]), 4)  # L0.attn, L0.mlp, L1.attn, L1.mlp

        pat = run_activation_patching(model, split, device="cpu")
        self.assertEqual(len(pat["results"]), 4)

        # Patching hook_resid_final (the full residual stream right before ln_f) must recover ~100%!
        full_pat = run_activation_patching(
            model, split, device="cpu", hook_targets={"resid_final": "hook_resid_final"}
        )
        self.assertAlmostEqual(full_pat["results"][0]["patched_logit"], full_pat["clean_logit"], places=4)


class TestGeometryAndSpectra(unittest.TestCase):
    def test_embedding_geometry_catches_antipodal_alignment(self):
        """Construct wte with exact antipodal pairs e_b = -e_a and verify |cos| NN hits 100%."""
        torch.manual_seed(2)
        bundle = build_task_data(DataConfig(task="reverse", num_entities=80, word_size=1, seed=2))
        model = CausalLM(
            ModelConfig(
                vocab_size=bundle.vocab_size,
                d_model=32,
                n_layers=1,
                default_layer=LayerConfig(attention=AttentionConfig(n_heads=4)),
            )
        )
        with torch.no_grad():
            for q, t in bundle.metadata["unidir_entity_pairs"]:
                model.wte.weight[t] = -model.wte.weight[q]

        geom = compute_embedding_geometry(model, bundle)
        self.assertAlmostEqual(geom["unidir_cos_mean"], -1.0, places=4)
        self.assertAlmostEqual(geom["nn_signed_top1"], 0.0, places=4)  # Signed +cos misses antipodal!
        self.assertAlmostEqual(geom["nn_abs_top1"], 1.0, places=4)  # Unsigned |cos| catches 100%!

    def test_weight_spectra_stats_and_role_summary(self):
        model = CausalLM(
            ModelConfig(
                vocab_size=50,
                d_model=32,
                n_layers=2,
                default_layer=LayerConfig(attention=AttentionConfig(n_heads=4)),
                layer_overrides={0: {"mlp": {"kind": "tied"}}},
            )
        )
        spec = compute_weight_spectra(model)
        self.assertIn("mlp_sym", spec["role_summary"])
        self.assertIn("mlp_asym", spec["role_summary"])
        self.assertIn("attn_ov", spec["role_summary"])
        for m in spec["matrices"]:
            self.assertGreater(m["erank"], 1.0)
            self.assertLessEqual(m["erank_ratio"], 1.0 + 1e-5)


class TestFullReportAndPlots(unittest.TestCase):
    def test_full_analysis_renders_all_plots(self):
        torch.manual_seed(3)
        bundle = build_task_data(DataConfig(task="reverse", num_entities=80, word_size=1, seed=3))
        model = CausalLM(
            ModelConfig(
                vocab_size=bundle.vocab_size,
                d_model=32,
                n_layers=2,
                pos_encoding="rope",
                default_layer=LayerConfig(attention=AttentionConfig(n_heads=4)),
            )
        )
        fake_history = [
            {
                "epoch": ep,
                "train_loss": 2.0 / ep,
                "splits": {
                    "unidir_seen": {"accuracy": 0.2 * ep, "top5": 0.3 * ep, "mean_rank": 10.0 / ep},
                    "unidir_unseen": {"accuracy": 0.05 * ep, "top5": 0.1 * ep, "mean_rank": 20.0 / ep},
                },
                "dla_summary": {"seen_attn": 1.0 * ep, "seen_mlp": 0.5 * ep, "unseen_attn": 0.2, "unseen_mlp": 0.1},
            }
            for ep in (1, 2, 3)
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_full_analysis(
                model=model,
                bundle=bundle,
                device="cpu",
                run_name="unit_test_run",
                history=fake_history,
                out_dir=tmpdir,
                render_plots=True,
            )
            saved = report["saved_plots"]
            self.assertEqual(len(saved), 6)
            for path_str in saved.values():
                p = Path(path_str)
                self.assertTrue(p.exists())
                self.assertGreater(p.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
