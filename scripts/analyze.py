#!/usr/bin/env python3
"""Post-hoc mechanistic analysis & diagnostic plot generator for a saved run directory.

Example:
    python scripts/analyze.py --run-dir runs/zhu_4l_gpt --checkpoint final.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from glassbox import CausalLM, ExperimentConfig, build_task_data
from glassbox.analysis import run_full_analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full mechanistic diagnostics on a saved run.")
    parser.add_argument("--run-dir", type=str, required=True, help="Run directory containing config.yaml and checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="final.pt", help="Checkpoint filename (default: final.pt).")
    parser.add_argument("--ablation-mode", type=str, default="mean", choices=["mean", "zero"])
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    cfg = ExperimentConfig.from_yaml(run_dir / "config.yaml")
    data = build_task_data(cfg.data)
    if cfg.model.vocab_size is None:
        cfg.model.vocab_size = data.vocab_size

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = CausalLM(cfg.model).to(device)

    ckpt_path = run_dir / args.checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    history = []
    jsonl_path = run_dir / "metrics.jsonl"
    if jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as f:
            history = [json.loads(line) for line in f if line.strip()]

    report = run_full_analysis(
        model=model,
        bundle=data,
        device=device,
        run_name=cfg.name,
        ablation_mode=args.ablation_mode,
        history=history,
        out_dir=run_dir,
        render_plots=True,
    )
    print(f"Saved analysis report and {len(report.get('saved_plots', {}))} plots to {run_dir / 'plots'}")


if __name__ == "__main__":
    main()
