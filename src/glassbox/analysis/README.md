# Mechanistic Analysis & Visual Diagnostics (`glassbox.analysis`)

The `glassbox.analysis` module provides a hook-based interpretability, causal intervention, geometry, and visualization suite built around `HookPoint`s in `glassbox.nn`. Every tool operates on the model's standard `forward()` pass without duplicating model logic.

---

## Diagnostic Rulebook: When to Use What

Treat analysis as a **four-step funnel**: start with cheap behavioral metrics during training, localize circuits with observational attribution, prove causality with interventions, and audit embeddings/weights for optimization shortcuts.

> **Note:** The concrete examples and interpretation notes below are framed around the synthetic reversal-curse and relational tasks (`reverse`, `chain_graph`, `chain_cot`), though the underlying tools (`HookPoint` tracing, DLA, Logit Lens, ablation, patching, and weight SVD spectra) apply to any `CausalLM` task.
>
> **Why `unidir_seen` is tracked alongside `unidir_unseen`:** `unidir_seen` is *not* a validation split—it contains the **trained** forward direction `(a_i, r_1) → b_i` of the exact same pairs whose reverse `(b_i, r_2) → a_i` is held out in `unidir_unseen`. Tracking both side-by-side gives an apples-to-apples comparison on identical entities, isolating directional asymmetry in loss, DLA, and causal interventions.

| Step | Question | Tool & Module | Literature / Origin | Generated Plot | How to Interpret & Key Pitfalls |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Behavioral Diagnosis** | *"Is the model failing completely, or is the true target nearly winning?"* | `evaluate_split` (`train/eval.py`): `loss`, `top1`, `top5`, `mrr`, `mean_rank`, `self_echo_rate`, `target_logit_centered` | Standard link-prediction & reversal-curse metrics ([Bordes et al., 2013](https://proceedings.neurips.cc/paper/2013/hash/1ce9277b99cc6ae0311c8e658e390c50-Abstract.html); [Zhu et al., 2024](https://arxiv.org/abs/2405.04669)) | `01_training_dynamics.png` | Top-1 accuracy is a harsh cliff. A model can improve unseen `mean_rank` from `400 → 2` while Top-1 stays `0%` due to self-echo (`B → B`) or wrong-neighbor collisions (`B, r_2 → C`). Watch `unidir_unseen` val loss alongside train loss to distinguish memorizing/sharpening from late-epoch grokking. |
| **2. Coarse Localization (Observational)** | *"Which layer and sublayer (Embed, Attn, MLP) is directly writing the answer to the output logits?"* | `compute_direct_logit_attribution` (`analysis/attribution.py`): **Exact DLA** + **Logit Lens** | [Elhage et al. (2021)](https://transformer-circuits.pub/2021/framework/index.html); [nostalgebraist (2020, Logit Lens)](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens); [Wang et al. (2022, IOI)](https://arxiv.org/abs/2211.00593); [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) | `02_direct_logit_attribution.png`<br>`03_logit_lens.png` | **Positive DLA**: component pushes target logit *above* the vocab mean. **Negative DLA**: component actively suppresses the target token (e.g., cleanup/copy-suppression or wrong-direction interference). Always check `Recon err` (`~1e-6`) to confirm no missing residual branches. **Pitfall:** DLA only captures *direct* writing to `lm_head`, missing indirect multi-layer paths. |
| **3. Causal Verification (Interventional)** | *"Is sublayer X actually **necessary** or **sufficient** for retrieving the fact (including indirect paths)?"* | `run_sublayer_ablation` (`mean` / `zero`) & `run_activation_patching` (`analysis/interventions.py`) | [Meng et al. (2022, ROME)](https://arxiv.org/abs/2202.05262); [Wang et al. (2022, IOI)](https://arxiv.org/abs/2211.00593); [Heimersheim & Nanda (2024)](https://arxiv.org/abs/2404.15255) | `04_causal_interventions.png` | **Mean-ablation** knocks out a sublayer across all positions to test *necessity* (prefer `mean` over `zero` to avoid out-of-distribution shifts). Compare the ablation bar (**total = direct + indirect effect**) against the overlaid orange **DLA diamond** (**direct effect only**): a tall bar with a small diamond reveals an **indirect circuit**. **Activation patching** copies clean activations into corrupted-entity prompts to test *sufficiency* (`100%` recovery = that sublayer carries the fact lookup). |
| **4. Shortcut & Geometry Audits** | *"Did facts leak into the embedding table, and how did the optimizer shape the weights?"* | `compute_embedding_geometry` & `compute_weight_spectra` (`analysis/geometry.py`) | Embedding probing ([Zhu et al., 2024](https://arxiv.org/abs/2405.04669)); Effective Rank ([Roy & Vetterli, 2007](https://infoscience.epfl.ch/handle/20.500.14299/10320)) | `05_embedding_geometry.png`<br>`06_weight_spectra.png` | **Embedding audit:** Checks full `cos(wte[a], wte[b])` distributions plus both **signed (`+cos`)** and **unsigned (`abs(cos)`)** zero-layer NN recall. Comparing signed vs. unsigned distinguishes **positive collapse** (`e_a ≈ +e_b`: both high) from **antipodal pairing** (`e_a ≈ -e_b`: signed ≈ 0, unsigned high). Confirm embedding shortcuts causally with `freeze_embeddings: true`.<br>**Weight spectra:** Compares singular value decay and effective rank (`erank = exp(H(σ / Σσ))`) by semantic role—e.g., AdamW + high WD induces low-rank compression, while Muon/Scion flatten spectra toward full rank. |

---

## Plot-by-Plot Guide (2-Layer Quick Test Example)

Running `scripts/train.py` (with `run_causal_eval_at_end: true`) or `scripts/analyze.py --run-dir <dir>` saves `analysis.json` and six figures under `<run_dir>/plots/`. The examples below were generated from a 2-layer baseline quick test (`python scripts/train.py --config configs/baselines/zhu_2l_gpt.yaml`):

### 1. Training Dynamics (`01_training_dynamics.png`)
Three-panel overview over epochs: (A) Train vs. Validation (`unidir_unseen`) cross-entropy loss on a log scale, (B) Seen Top-1, Unseen Top-1/Top-5, and Collision rates, (C) Periodic Attn vs. MLP DLA (or Unseen Mean Rank if periodic DLA is disabled).

![Training Dynamics](assets/01_training_dynamics.png)

### 2. Direct Logit Attribution (`02_direct_logit_attribution.png`)
Exact additive per-component centered target logit breakdown (`embed`, `L0.attn`, `L0.mlp`, ..., `ln_f.bias`) for `unidir_seen` vs. `unidir_unseen`. Works for both standard Pre-LN residuals and multi-stream `mHC` residuals.

![Direct Logit Attribution](assets/02_direct_logit_attribution.png)

### 3. Logit Lens Depth Trajectory (`03_logit_lens.png`)
Projects the intermediate residual stream after every sublayer through `ln_f + lm_head` to show where the true target logit emerges and whether query self-echo spikes or gets suppressed by later layers.

![Logit Lens](assets/03_logit_lens.png)

### 4. Causal Interventions — Necessity vs. Sufficiency (`04_causal_interventions.png`)
- **Left (Necessity / Mean-Ablation):** Knocks out each sublayer with its dataset mean across all positions and plots the target logit drop (bars) alongside direct DLA (orange diamonds) so indirect circuits stand out visually.
- **Right (Sufficiency / Activation Patching):** Builds **corrupted-entity prompts** by permuting *only* the query entity across examples in the split (guaranteed derangement, e.g., replacing `(Tom, parent_of)` with `(Alice, parent_of)` while keeping the relation token identical). For each sublayer, patches the clean activation into the corrupted forward pass and measures `%` logit recovery toward the clean target (`"John"`).

![Causal Interventions](assets/04_causal_interventions.png)

### 5. Embedding Geometry Audit (`05_embedding_geometry.png`)
Left: overlaid cosine similarity histograms over `[-1, +1]` for bidirectional, unidirectional, and random token pairs. Right: signed (`+cos`) vs. unsigned (`|cos|`) zero-layer nearest-neighbor recall.

![Embedding Geometry](assets/05_embedding_geometry.png)

### 6. Weight Singular Value Spectra (`06_weight_spectra.png`)
Left: normalized log-scale singular value curves ($\sigma_k / \sigma_1$) by semantic role—a **steep drop** indicates low-rank compression (few dominant directions), whereas a **flat curve** indicates full-rank, nearly orthogonal weights. Right: per-matrix effective rank utilization ($\exp(H(\sigma / \sum \sigma)) / \min(m, n)$).

![Weight Spectra](assets/06_weight_spectra.png)

---

## Extending Diagnostics to New Modules

All tracing and intervention functions operate on generic `HookPoint` names rather than hardcoded layer types:

```python
# 1. Inside any new nn.Module, wrap the activation you want to inspect:
self.hook_my_branch = HookPoint("my_branch")

# 2. Record it cleanly without touching forward():
logits, cache = run_with_cache(model, input_ids, names=["blocks.0.mlp.hook_my_branch"])

# 3. Test causal necessity or sufficiency on it directly:
ablation = run_sublayer_ablation(
    model, split, device,
    hook_targets={"L0.my_branch": "blocks.0.mlp.hook_my_branch"},
)

# 4. Register a custom plot in PLOT_REGISTRY:
from glassbox.analysis import PLOT_REGISTRY
PLOT_REGISTRY["07_my_custom_plot"] = plot_my_branch
```
