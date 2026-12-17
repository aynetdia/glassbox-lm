#!/usr/bin/env python3
"""Single CLI entry point for training a glassbox-lm experiment from YAML.

Example:
    python scripts/train.py --config configs/baselines/zhu_4l_gpt.yaml
    python scripts/train.py --config configs/baselines/zhu_4l_gpt.yaml \\
        --set optim.name=muon train.num_epochs=200 train.output_dir=runs/muon_4l
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml

from glassbox import CausalLM, ExperimentConfig, Trainer, build_optimizer, build_task_data
from glassbox.analysis import make_periodic_dla_callback, run_full_analysis
from glassbox.train import seed_everything


def _apply_dot_overrides(raw_cfg: Dict[str, Any], overrides: List[str]) -> Dict[str, Any]:
    """Apply ``key.subkey=value`` CLI overrides (parsed as YAML scalars/lists/dicts)."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must use 'key.path=value' syntax, got {item!r}.")
        path, raw_val = item.split("=", 1)
        value = yaml.safe_load(raw_val)
        parts = path.split(".")
        cursor = raw_cfg
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value
    return raw_cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a glassbox-lm model from a YAML config.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML experiment config.")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VAL",
        help="Optional dot-path overrides, e.g. optim.name=scion train.num_epochs=200",
    )
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g. 'cuda:0', 'cpu').")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-eval console logging.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if args.set:
        raw = _apply_dot_overrides(raw, args.set)

    cfg = ExperimentConfig.from_dict(raw)
    seed_everything(cfg.train.seed)

    data = build_task_data(cfg.data)
    if cfg.model.vocab_size is None:
        cfg.model.vocab_size = data.vocab_size

    model = CausalLM(cfg.model)
    optimizer = build_optimizer(model, cfg.optim)

    callbacks = [make_periodic_dla_callback()] if cfg.train.log_attribution else []

    trainer = Trainer(
        cfg=cfg,
        model=model,
        data=data,
        optimizer=optimizer,
        device=args.device,
        eval_callbacks=callbacks,
        verbose=not args.quiet,
    )
    summary = trainer.train()

    if cfg.train.run_causal_eval_at_end:
        out_dir = Path(cfg.train.output_dir)
        history = []
        jsonl_path = out_dir / "metrics.jsonl"
        if jsonl_path.exists():
            with jsonl_path.open("r", encoding="utf-8") as f:
                history = [json.loads(line) for line in f if line.strip()]
        run_full_analysis(
            model=model,
            bundle=data,
            device=trainer.device,
            run_name=cfg.name,
            history=history,
            out_dir=out_dir,
            render_plots=True,
        )

    if not args.quiet:
        best_acc = summary.get("best_primary_accuracy")
        acc_str = f"best_{summary['primary_split']}_acc={best_acc*100:.1f}% | " if best_acc is not None else ""
        print(
            f"\nFinished '{summary['name']}' in {summary['elapsed_sec']}s | "
            f"{acc_str}logs -> {cfg.train.output_dir}"
        )


if __name__ == "__main__":
    main()
