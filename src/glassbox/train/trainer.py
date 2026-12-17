"""Observable training engine for glassbox-lm."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..config import ExperimentConfig
from ..data.base import IGNORE_INDEX, TaskBundle
from ..nn import CausalLM
from ..optim import MultiOptimizer, build_optimizer
from .eval import evaluate_all_splits
from .logging import RunLogger

EvalCallback = Callable[[CausalLM, TaskBundle, int, torch.device], Dict[str, Any]]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Trainer:
    """Clean, observable training loop with JSONL/W&B logging and pluggable diagnostic callbacks."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        model: CausalLM,
        data: TaskBundle,
        optimizer: Optional[MultiOptimizer] = None,
        device: Optional[torch.device | str] = None,
        eval_callbacks: Optional[List[EvalCallback]] = None,
        verbose: bool = True,
    ):
        self.cfg = cfg
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.data = data
        self.optimizer = optimizer if optimizer is not None else build_optimizer(self.model, cfg.optim)
        self.eval_callbacks = eval_callbacks or []
        self.verbose = verbose

        self.output_dir = Path(cfg.train.output_dir)
        self.logger = RunLogger(self.output_dir, cfg)

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    def _compute_loss(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = self.model(input_ids)  # [B, T, V]
        shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
        shift_labels = labels[:, 1:].reshape(-1)
        return F.cross_entropy(shift_logits, shift_labels, ignore_index=IGNORE_INDEX)

    def _run_eval(self, epoch: int, train_loss: float, step: int) -> Dict[str, Any]:
        split_metrics = evaluate_all_splits(self.model, self.data, device=self.device)
        record: Dict[str, Any] = {
            "epoch": epoch,
            "step": step,
            "train_loss": train_loss,
            "splits": split_metrics,
        }
        for cb in self.eval_callbacks:
            extra = cb(self.model, self.data, epoch, self.device)
            if extra:
                record.update(extra)
        return record

    def _save_checkpoint(self, filename: str, epoch: int, step: int) -> None:
        ckpt_path = self.output_dir / filename
        torch.save(
            {
                "epoch": epoch,
                "step": step,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.cfg.to_dict(),
            },
            ckpt_path,
        )

    def train(self) -> Dict[str, Any]:
        """Run the full training loop and return the final run summary dictionary."""
        t0 = time.time()
        seed_everything(self.cfg.train.seed)

        # Persist resolved config + metadata upfront for full reproducibility
        self.cfg.to_yaml(self.output_dir / "config.yaml")
        self.logger.write_json(
            "run_info.json",
            {
                "model": self.model.summary(),
                "data": self.data.summary(),
                "optimizer": self.optimizer.summary(),
                "device": str(self.device),
            },
        )

        train_loader = DataLoader(
            self.data.train,
            batch_size=self.cfg.train.batch_size,
            shuffle=True,
        )

        eval_enabled = self.cfg.train.eval_every > 0 and len(self.data.splits) > 0
        primary_split = (
            "unidir_unseen"
            if "unidir_unseen" in self.data.splits
            else next(iter(self.data.splits), None)
        )
        best_primary_acc = -1.0
        global_step = 0
        last_record: Dict[str, Any] = {}
        final_train_loss = float("nan")

        try:
            for epoch in range(1, self.cfg.train.num_epochs + 1):
                self.model.train()
                epoch_loss_sum = 0.0
                epoch_batches = 0

                for input_ids, labels in train_loader:
                    input_ids = input_ids.to(self.device)
                    labels = labels.to(self.device)

                    self.optimizer.zero_grad(set_to_none=True)
                    loss = self._compute_loss(input_ids, labels)
                    loss.backward()

                    if self.cfg.optim.grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.cfg.optim.grad_clip
                        )
                    self.optimizer.step()

                    epoch_loss_sum += float(loss.item())
                    epoch_batches += 1
                    global_step += 1

                final_train_loss = epoch_loss_sum / max(epoch_batches, 1)

                should_eval = eval_enabled and (
                    epoch == 1
                    or epoch % self.cfg.train.eval_every == 0
                    or epoch == self.cfg.train.num_epochs
                )
                if should_eval:
                    record = self._run_eval(epoch=epoch, train_loss=final_train_loss, step=global_step)
                    self.logger.log(record, step=epoch)
                    last_record = record

                    if primary_split is not None:
                        primary_acc = record["splits"].get(primary_split, {}).get("accuracy", 0.0)
                        if primary_acc > best_primary_acc:
                            best_primary_acc = primary_acc
                            if self.cfg.train.save_checkpoints:
                                self._save_checkpoint("best.pt", epoch=epoch, step=global_step)

                    if self.verbose:
                        parts = [
                            f"[ep {epoch:4d}/{self.cfg.train.num_epochs}]",
                            f"loss={final_train_loss:.4f}",
                        ]
                        for split_name, m in record["splits"].items():
                            parts.append(
                                f"{split_name}={m['accuracy']*100:5.1f}% (rk={m['mean_rank']:5.1f})"
                            )
                        print(" | ".join(parts))

            if self.cfg.train.save_checkpoints:
                self._save_checkpoint(
                    "final.pt", epoch=self.cfg.train.num_epochs, step=global_step
                )

            summary = {
                "name": self.cfg.name,
                "elapsed_sec": round(time.time() - t0, 2),
                "final_epoch": self.cfg.train.num_epochs,
                "global_step": global_step,
                "final_train_loss": final_train_loss,
                "primary_split": primary_split,
                "best_primary_accuracy": best_primary_acc if eval_enabled else None,
                "final_splits": last_record.get("splits", {}),
            }
            self.logger.write_json("summary.json", summary)
            return summary
        finally:
            self.logger.close()
