"""glassbox-lm: A transparent, composable PyTorch Transformer lab."""

from .config import (
    AttentionConfig,
    DataConfig,
    ExperimentConfig,
    LayerConfig,
    MLPConfig,
    ModelConfig,
    OptimConfig,
    ResidualConfig,
    TrainConfig,
)
from .data import TaskBundle, TokenSplit, build_task_data
from .nn import CausalLM, HookPoint, TransformerBlock
from .optim import MultiOptimizer, build_optimizer
from .train import Trainer, evaluate_all_splits, evaluate_split

__all__ = [
    "AttentionConfig",
    "CausalLM",
    "DataConfig",
    "ExperimentConfig",
    "HookPoint",
    "LayerConfig",
    "MLPConfig",
    "ModelConfig",
    "MultiOptimizer",
    "OptimConfig",
    "ResidualConfig",
    "TaskBundle",
    "TokenSplit",
    "TrainConfig",
    "Trainer",
    "TransformerBlock",
    "build_optimizer",
    "build_task_data",
    "evaluate_all_splits",
    "evaluate_split",
]
