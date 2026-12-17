"""Unit tests for optimizers, synthetic datasets, and the training loop."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from glassbox import (
    AttentionConfig,
    CausalLM,
    DataConfig,
    ExperimentConfig,
    LayerConfig,
    MLPConfig,
    ModelConfig,
    OptimConfig,
    ResidualConfig,
    TrainConfig,
    Trainer,
    build_optimizer,
    build_task_data,
)
from glassbox.data.base import IGNORE_INDEX


class TestOptimizers(unittest.TestCase):
    def _build_small_model(self, freeze_embeddings: bool = False, mhc: bool = False) -> CausalLM:
        return CausalLM(
            ModelConfig(
                vocab_size=32,
                d_model=32,
                n_layers=2,
                pos_encoding="rope",
                tie_word_embeddings=True,
                freeze_embeddings=freeze_embeddings,
                residual=ResidualConfig(kind="mhc", num_streams=4) if mhc else ResidualConfig(kind="standard"),
                default_layer=LayerConfig(
                    attention=AttentionConfig(kind="mha", n_heads=4),
                    mlp=MLPConfig(kind="standard"),
                ),
                layer_overrides={0: {"mlp": {"kind": "tied"}}},
            )
        )

    def test_all_four_optimizers_step_and_reduce_loss(self):
        optim_configs = [
            OptimConfig(name="sgd", lr=0.1, momentum=0.9),
            OptimConfig(name="adamw", lr=1e-2, weight_decay=0.01, role_weight_decay={"attn_ov": 0.5}),
            OptimConfig(name="muon", lr=1e-2, matrix_lr=0.05, momentum=0.95, nesterov=True),
            OptimConfig(name="scion", lr=1e-2, matrix_lr=0.05, momentum=0.9, scion_embed_mode="adamw"),
            OptimConfig(
                name="scion",
                lr=1e-2,
                matrix_lr=0.05,
                momentum=0.9,
                scion_embed_mode="colnorm",
                role_radius={"attn_ov": 0.2},
            ),
            OptimConfig(
                name="scion",
                lr=1e-2,
                matrix_lr=0.05,
                momentum=0.9,
                scion_embed_mode="sign",
                scion_constrained=False,
            ),
        ]

        torch.manual_seed(0)
        x = torch.randint(0, 32, (8, 5))

        for ocfg in optim_configs:
            with self.subTest(opt=ocfg.name, embed_mode=ocfg.scion_embed_mode):
                torch.manual_seed(42)
                model = self._build_small_model(mhc=(ocfg.name in ("muon", "scion")))
                opt = build_optimizer(model, ocfg)

                losses = []
                for _ in range(5):
                    opt.zero_grad()
                    logits = model(x)
                    loss = torch.nn.functional.cross_entropy(
                        logits[:, :-1].reshape(-1, 32), x[:, 1:].reshape(-1)
                    )
                    loss.backward()
                    opt.step()
                    losses.append(float(loss.item()))

                self.assertLess(losses[-1], losses[0], f"Loss did not decrease for {ocfg.name}: {losses}")

    def test_frozen_embeddings_stay_unchanged_under_scion_and_adamw(self):
        for name in ("adamw", "scion"):
            with self.subTest(opt=name):
                model = self._build_small_model(freeze_embeddings=True)
                wte_before = model.wte.weight.detach().clone()
                opt = build_optimizer(model, OptimConfig(name=name, lr=1e-2, matrix_lr=0.05))
                x = torch.randint(0, 32, (4, 5))
                model(x).pow(2).mean().backward()
                opt.step()
                self.assertTrue(torch.equal(model.wte.weight, wte_before))


class TestDatasets(unittest.TestCase):
    def test_reverse_dataset_disjoint_unseen_and_label_masking(self):
        bundle = build_task_data(
            DataConfig(task="reverse", num_entities=200, word_size=1, bidir_fraction=0.7, loss_last_word_only=True, seed=7)
        )
        self.assertEqual(bundle.vocab_size, 202)
        self.assertIn("collision", bundle.splits)

        # Verify zero overlap between train and unseen reverse test sequences
        train_set = {tuple(row.tolist()) for row in bundle.train.input_ids}
        unseen_set = {tuple(row.tolist()) for row in bundle.splits["unidir_unseen"].input_ids}
        self.assertEqual(len(train_set & unseen_set), 0)

        # Verify prefix tokens are masked with IGNORE_INDEX (-100) and target is unmasked
        inp, lbl = bundle.train[0]
        self.assertEqual(inp.shape, (3,))
        self.assertEqual(lbl[0].item(), IGNORE_INDEX)
        self.assertEqual(lbl[1].item(), IGNORE_INDEX)
        self.assertEqual(lbl[2].item(), inp[2].item())

    def test_reverse_symmetric_relation_and_multitoken(self):
        bundle = build_task_data(
            DataConfig(
                task="reverse",
                num_entities=120,
                word_size=2,
                symmetric_relation=True,
                loss_last_word_only=True,
                seed=11,
            )
        )
        self.assertNotIn("collision", bundle.splits)
        inp, lbl = bundle.train[0]
        self.assertEqual(inp.shape, (5,))
        self.assertEqual(inp[2].item(), 0)  # Single shared relation token 0
        self.assertEqual(lbl[:3].tolist(), [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX])
        self.assertEqual(lbl[3:].tolist(), inp[3:].tolist())

    def test_chain_graph_dataset_structure_and_disjointness(self):
        bundle = build_task_data(
            DataConfig(task="chain_graph", num_entities=300, n_chains=100, bidir_fraction=0.7, seed=3)
        )
        self.assertEqual(bundle.vocab_size, 302)
        # 70 bidir chains * 4 edges + 30 unidir chains * 2 edges = 340 train edges
        self.assertEqual(len(bundle.train), 340)
        self.assertEqual(len(bundle.splits["unidir_unseen"]), 30)

        train_set = {tuple(row.tolist()) for row in bundle.train.input_ids}
        unseen_set = {tuple(row.tolist()) for row in bundle.splits["unidir_unseen"].input_ids}
        self.assertEqual(len(train_set & unseen_set), 0)

    def test_chain_cot_dataset_structure_and_disjointness(self):
        bundle = build_task_data(
            DataConfig(task="chain_cot", num_entities=200, word_size=1, bidir_fraction=0.7, seed=5)
        )
        self.assertEqual(bundle.vocab_size, 202)
        self.assertIn("seen_hop2", bundle.splits)
        self.assertIn("unidir_unseen", bundle.splits)
        # All held-out two-hop queries use relation token 1 and never appear in train
        self.assertTrue((bundle.splits["unidir_unseen"].input_ids[:, 1] == 1).all())
        train_set = {tuple(row.tolist()) for row in bundle.train.input_ids}
        unseen_set = {tuple(row.tolist()) for row in bundle.splits["unidir_unseen"].input_ids}
        self.assertEqual(len(train_set & unseen_set), 0)


class TestTrainerEndToEnd(unittest.TestCase):
    def test_trainer_writes_config_jsonl_summary_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ExperimentConfig(
                name="smoke_trainer",
                model=ModelConfig(
                    d_model=32,
                    n_layers=1,
                    max_seq_len=8,
                    pos_encoding="rope",
                    default_layer=LayerConfig(
                        attention=AttentionConfig(kind="mha", n_heads=4),
                        mlp=MLPConfig(kind="standard"),
                    ),
                ),
                data=DataConfig(task="reverse", num_entities=80, word_size=1, seed=0),
                optim=OptimConfig(name="adamw", lr=3e-3),
                train=TrainConfig(
                    num_epochs=6,
                    batch_size=32,
                    eval_every=3,
                    save_checkpoints=True,
                    output_dir=tmpdir,
                    seed=0,
                ),
            )
            data = build_task_data(cfg.data)
            cfg.model.vocab_size = data.vocab_size
            model = CausalLM(cfg.model)

            callback_calls = []
            trainer = Trainer(
                cfg=cfg,
                model=model,
                data=data,
                device="cpu",
                eval_callbacks=[lambda _m, _d, ep, _dev: (callback_calls.append(ep), {"custom_ep": ep})[1]],
                verbose=False,
            )
            summary = trainer.train()

            out_dir = Path(tmpdir)
            self.assertTrue((out_dir / "config.yaml").exists())
            self.assertTrue((out_dir / "run_info.json").exists())
            self.assertTrue((out_dir / "metrics.jsonl").exists())
            self.assertTrue((out_dir / "summary.json").exists())
            self.assertTrue((out_dir / "best.pt").exists())
            self.assertTrue((out_dir / "final.pt").exists())

            lines = (out_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 3)  # epochs 1, 3, 6
            first_rec = json.loads(lines[0])
            self.assertEqual(first_rec["custom_ep"], 1)
            self.assertIn("unidir_unseen", first_rec["splits"])
            self.assertEqual(callback_calls, [1, 3, 6])
            self.assertEqual(summary["final_epoch"], 6)

    def test_trainer_disables_eval_when_eval_every_zero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ExperimentConfig(
                name="no_eval_test",
                model=ModelConfig(
                    d_model=32,
                    n_layers=1,
                    max_seq_len=8,
                    default_layer=LayerConfig(attention=AttentionConfig(n_heads=4)),
                ),
                data=DataConfig(task="reverse", num_entities=80, seed=0),
                train=TrainConfig(num_epochs=3, batch_size=32, eval_every=0, output_dir=tmpdir),
            )
            data = build_task_data(cfg.data)
            cfg.model.vocab_size = data.vocab_size
            summary = Trainer(cfg, CausalLM(cfg.model), data, device="cpu", verbose=False).train()
            self.assertIsNone(summary["best_primary_accuracy"])
            self.assertEqual(summary["final_splits"], {})


if __name__ == "__main__":
    unittest.main()
