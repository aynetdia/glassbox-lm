# glassbox-lm

A transparent, barebones PyTorch Transformer library for investigating where and how language models store factual relationships, with a focus on architectural symmetry, knowledge storage/manipulation ([Allen-Zhu & Li, 2023a](https://arxiv.org/abs/2309.14316); [2023b](https://arxiv.org/abs/2309.14402)), and the reversal curse ([Zhu et al., 2024](https://arxiv.org/abs/2405.04669)).

## Design Philosophy

- **Native, composable PyTorch building blocks:** No HuggingFace monkey-patching or hidden runtime state. Every component—positional encoding, attention, MLP, normalization, and residual stream—is a clean, standalone `nn.Module` using standard `nn.Linear` (`[d_out, d_in]`) conventions.
- **Per-layer architectural flexibility:** Configure positional encodings (`nope`, `absolute`, `relative`, `rope`, `alibi`), attention (`mha`, `mqa`, `gqa`), MLPs (`standard`, `swiglu`, `tied`, `hybrid`, `none`), residual streams (`standard`, `mhc`), and embeddings (`tied`/`untied`, `trainable`/`frozen`) from typed YAML configs—including per-layer overrides.
- **Hook-based observability (`HookPoint`):** Every sublayer exposes named `HookPoint` modules so Direct Logit Attribution (DLA), Logit Lens, causal ablation, and activation patching operate generically without duplicating `forward()`. See [`src/glassbox/analysis/README.md`](src/glassbox/analysis/README.md) for the diagnostic guide and example plots.
- **Optimizer integrations:** Supports `torch.optim.SGD`, `torch.optim.AdamW`, `torch.optim.Muon`, and EPFL's official implementation of [`Scion`](https://github.com/LIONS-EPFL/scion), with per-role parameter grouping (applying separate optimizers, weight decay, or norm constraints to roles such as `attn_ov`, `mlp_sym`, `mlp_asym`, `embed`, and `norm_1d`).

## Quickstart

```bash
# Install in editable mode
pip install -e .

# Run a 2-layer baseline reversal-curse experiment (~3s on GPU)
# Automatically writes config.yaml, metrics.jsonl, analysis.json, and diagnostic plots
python scripts/train.py --config configs/baselines/zhu_2l_gpt.yaml

# Override any config field from the CLI
python scripts/train.py --config configs/baselines/zhu_2l_gpt.yaml \
    --set optim.name=muon train.num_epochs=300 train.output_dir=runs/zhu_2l_muon

# Re-run mechanistic analysis & plots on a saved checkpoint
python scripts/analyze.py --run-dir runs/zhu_2l_gpt --checkpoint final.pt

# Run unit tests
python -m unittest discover -s tests -v
```

## Repository Layout

```text
glassbox-lm/
├── configs/                # Composable YAML experiment presets
├── src/glassbox/
│   ├── config.py           # Typed dataclass + YAML configuration schema
│   ├── nn/                 # Composable Transformer building blocks & HookPoints
│   ├── optim/              # Optimizer factory & per-role parameter grouping
│   ├── data/               # Synthetic relational datasets (reverse, chain_graph, chain_cot)
│   ├── analysis/           # TraceCache, DLA, causal interventions, geometry, & plots
│   └── train/              # Observable training loop (JSONL + optional W&B)
├── scripts/                # CLI entry points (train.py, analyze.py)
└── tests/                  # Unit tests for shapes, causality, symmetry, and diagnostics
```

## Citation

If you find `glassbox-lm` useful in your research, please consider citing it:

```bibtex
@software{glassbox_lm_2026,
  author  = {Ansar Aynetdinov},
  title   = {glassbox-lm: A Transparent and Composable Transformer Analysis Tool},
  year    = {2026},
  url     = {https://github.com/aynetdia/glassbox-lm}
}
```

## License

MIT License (see [`LICENSE`](LICENSE)). Includes EPFL's MIT-licensed `scion.py` in `src/glassbox/optim/_vendor/epfl_scion.py`.
