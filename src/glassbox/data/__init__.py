"""Dataset builders for synthetic relational tasks."""

from __future__ import annotations

from ..config import DataConfig
from .base import IGNORE_INDEX, TaskBundle, TokenSplit
from .synthetic import build_chain_cot_task, build_chain_graph_task, build_reverse_task


def build_task_data(cfg: DataConfig) -> TaskBundle:
    """Instantiate the configured task dataset bundle."""
    if cfg.task == "reverse":
        return build_reverse_task(cfg)
    if cfg.task == "chain_graph":
        return build_chain_graph_task(cfg)
    if cfg.task == "chain_cot":
        return build_chain_cot_task(cfg)
    raise ValueError(
        f"Unknown task: {cfg.task!r}. Expected 'reverse', 'chain_graph', or 'chain_cot'."
    )


__all__ = [
    "IGNORE_INDEX",
    "TaskBundle",
    "TokenSplit",
    "build_chain_cot_task",
    "build_chain_graph_task",
    "build_reverse_task",
    "build_task_data",
]
