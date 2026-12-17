"""Stage-1 behavioral evaluation metrics for relational sequence splits."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data.base import IGNORE_INDEX, TaskBundle, TokenSplit
from ..nn import CausalLM


@torch.no_grad()
def evaluate_split(
    model: CausalLM,
    split: TokenSplit,
    device: torch.device | str,
    batch_size: int = 128,
) -> Dict[str, float]:
    """Compute Top-1, Top-5, MRR, mean rank, self-echo rate, centered target logit, and loss.

    For multi-token entities (``word_size > 1``), also computes teacher-forced exact
    match and autoregressive greedy exact match across all ``word_size`` target tokens.
    """
    model.eval()
    loader = DataLoader(split, batch_size=batch_size, shuffle=False)
    k = split.word_size

    correct_top1 = 0
    correct_top5 = 0
    self_echo_top1 = 0
    tf_exact_cnt = 0
    ar_exact_cnt = 0
    total = 0

    ce_sum = 0.0
    ce_tokens = 0
    ranks_all: List[float] = []
    mrr_all: List[float] = []
    target_logits_centered: List[float] = []
    self_logits_centered: List[float] = []
    target_probs: List[float] = []

    for input_ids, labels in loader:
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        bsz = input_ids.size(0)
        total += bsz

        logits = model(input_ids)  # [B, T, V]

        # Standard shifted CE over non-masked target tokens
        shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
        shift_labels = labels[:, 1:].reshape(-1)
        valid_mask = shift_labels != IGNORE_INDEX
        if valid_mask.any():
            ce_sum += F.cross_entropy(
                shift_logits, shift_labels, ignore_index=IGNORE_INDEX, reduction="sum"
            ).item()
            ce_tokens += int(valid_mask.sum().item())

        # First target token prediction lives at position -(k + 1), predicting input_ids[:, -k]
        pred_logits = logits[:, -(k + 1), :]  # [B, V]
        targets = input_ids[:, -k]  # [B]
        query_first = input_ids[:, 0]  # [B]

        row_idx = torch.arange(bsz, device=device)
        probs = F.softmax(pred_logits.float(), dim=-1)
        target_probs.extend(probs[row_idx, targets].cpu().tolist())

        mean_logit = pred_logits.mean(dim=-1)
        t_logit = pred_logits[row_idx, targets]
        q_logit = pred_logits[row_idx, query_first]
        target_logits_centered.extend((t_logit - mean_logit).cpu().tolist())
        self_logits_centered.extend((q_logit - mean_logit).cpu().tolist())

        preds = pred_logits.argmax(dim=-1)
        correct_top1 += int((preds == targets).sum().item())

        if k == 1:
            self_echo_top1 += int((preds == query_first).sum().item())
        else:
            self_echo_top1 += int((preds.unsqueeze(-1) == input_ids[:, :k]).any(dim=-1).sum().item())

        top5_k = min(5, pred_logits.size(-1))
        top5 = pred_logits.topk(top5_k, dim=-1).indices
        correct_top5 += int((top5 == targets.unsqueeze(-1)).any(dim=-1).sum().item())

        ranks = (pred_logits > t_logit.unsqueeze(-1)).sum(dim=-1).float() + 1.0
        ranks_all.extend(ranks.cpu().tolist())
        mrr_all.extend((1.0 / ranks).cpu().tolist())

        if k > 1:
            tf_preds = logits[:, -(k + 1) : -1, :].argmax(dim=-1)  # [B, k]
            tf_exact_cnt += int((tf_preds == input_ids[:, -k:]).all(dim=-1).sum().item())

            cur = input_ids[:, : k + 1]  # [entity_0..entity_{k-1}, rel]
            for _ in range(k):
                step_logits = model(cur)[:, -1, :]
                next_tok = step_logits.argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, next_tok], dim=-1)
            ar_exact_cnt += int((cur[:, k + 1 :] == input_ids[:, -k:]).all(dim=-1).sum().item())

    tok0_acc = correct_top1 / max(total, 1)
    metrics = {
        "n": float(total),
        "loss": ce_sum / max(ce_tokens, 1),
        "accuracy": tok0_acc if k == 1 else (ar_exact_cnt / max(total, 1)),
        "top1": tok0_acc,
        "top5": correct_top5 / max(total, 1),
        "mrr": float(np.mean(mrr_all)),
        "mean_rank": float(np.mean(ranks_all)),
        "self_echo_rate": self_echo_top1 / max(total, 1),
        "mean_prob": float(np.mean(target_probs)),
        "target_logit_centered": float(np.mean(target_logits_centered)),
        "self_logit_centered": float(np.mean(self_logits_centered)),
    }
    if k > 1:
        metrics["exact_match_tf"] = tf_exact_cnt / max(total, 1)
        metrics["exact_match_ar"] = ar_exact_cnt / max(total, 1)
    return metrics


def evaluate_all_splits(
    model: CausalLM,
    bundle: TaskBundle,
    device: torch.device | str,
    batch_size: int = 128,
) -> Dict[str, Dict[str, float]]:
    """Evaluate ``model`` across all named evaluation splits in ``bundle``."""
    return {
        name: evaluate_split(model, split, device=device, batch_size=batch_size)
        for name, split in bundle.splits.items()
    }
