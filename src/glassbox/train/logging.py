"""Structured JSONL and optional Weights & Biases (W&B) experiment logging."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

from ..config import ExperimentConfig


def _flatten_dict(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    """Flatten nested metric dicts using '/' separators for W&B logging."""
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_dict(v, prefix=key))
        elif isinstance(v, (int, float, bool)):
            out[key] = v
    return out


class RunLogger:
    """Writes per-checkpoint structured records to ``metrics.jsonl`` and optionally W&B."""

    def __init__(self, output_dir: Path, cfg: ExperimentConfig):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.output_dir / "metrics.jsonl"
        self._file = self.jsonl_path.open("a", encoding="utf-8")
        self._wandb_run = None

        if cfg.train.wandb_project:
            try:
                import wandb  # type: ignore

                self._wandb_run = wandb.init(
                    project=cfg.train.wandb_project,
                    name=cfg.train.wandb_run_name or cfg.name,
                    config=cfg.to_dict(),
                )
            except ImportError:
                warnings.warn(
                    "train.wandb_project is set, but 'wandb' is not installed. "
                    "Continuing with local JSONL logging only.",
                    stacklevel=2,
                )

    def log(self, record: Dict[str, Any], step: Optional[int] = None) -> None:
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()
        if self._wandb_run is not None:
            flat = _flatten_dict(record)
            self._wandb_run.log(flat, step=step)

    def write_json(self, filename: str, payload: Dict[str, Any]) -> Path:
        path = self.output_dir / filename
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return path

    def close(self) -> None:
        self._file.close()
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None
