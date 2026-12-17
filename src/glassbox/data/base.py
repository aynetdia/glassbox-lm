"""Core dataset abstractions shared across synthetic and language-modeling tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch.utils.data import Dataset

IGNORE_INDEX = -100


class TokenSplit(Dataset):
    """In-memory sequence split yielding ``(input_ids, labels)`` pairs.

    When ``loss_last_word_only=True``, all prefix positions before the final
    ``word_size`` target tokens are masked to ``IGNORE_INDEX (-100)`` in ``labels``,
    so the training loop can always run standard shifted cross-entropy without
    task-specific branching.
    """

    def __init__(
        self,
        sequences: Sequence[Sequence[int]],
        word_size: int = 1,
        loss_last_word_only: bool = True,
    ):
        if len(sequences) == 0:
            raise ValueError("TokenSplit requires at least one sequence.")
        self.word_size = word_size
        self.loss_last_word_only = loss_last_word_only
        self.input_ids = torch.tensor(sequences, dtype=torch.long)

        labels = self.input_ids.clone()
        if loss_last_word_only:
            labels[:, :-word_size] = IGNORE_INDEX
        self.labels = labels

    def __len__(self) -> int:
        return self.input_ids.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.input_ids[idx], self.labels[idx]


@dataclass
class TaskBundle:
    """Complete dataset bundle returned by task builders."""

    task: str
    vocab_size: int
    word_size: int
    train: TokenSplit
    splits: Dict[str, TokenSplit]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "vocab_size": self.vocab_size,
            "word_size": self.word_size,
            "train_size": len(self.train),
            "split_sizes": {k: len(v) for k, v in self.splits.items()},
        }
