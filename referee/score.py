"""Paired scoring of proposals on a shared batch."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from referee.model import label_loss, set_b


@dataclass
class ScoreRow:
    base_loss: float
    gains: np.ndarray  # float64, length K
    se: np.ndarray     # float64, length K


def score_proposals(model, b_global: torch.Tensor, deltas: list[torch.Tensor], batch: dict,
                    label_ids: list[int], own_idx: int | None = None) -> ScoreRow:
    """Score each proposal by the paired per-example loss reduction vs ``b_global``.

    ``gains[k] = mean(loss_base - loss_k)`` and
    ``se[k] = std(loss_base - loss_k, ddof=1) / sqrt(n)``. ``own_idx`` gets gain 0 and
    se 0 with no forward pass. With n < 2 examples the se is NaN (callers drop
    non-finite rows). The model is restored to ``b_global`` afterwards.
    """
    k_total = len(deltas)
    gains = np.zeros(k_total, dtype=np.float64)
    se = np.zeros(k_total, dtype=np.float64)
    b_base = b_global.detach().clone()
    try:
        with torch.no_grad():
            set_b(model, b_base)
            loss_base = label_loss(model, batch, label_ids).detach().double().cpu().numpy()
            n = loss_base.shape[0]
            for k, delta in enumerate(deltas):
                if own_idx is not None and k == own_idx:
                    continue
                set_b(model, b_base + delta)
                loss_k = label_loss(model, batch, label_ids).detach().double().cpu().numpy()
                diff = loss_base - loss_k
                gains[k] = diff.mean()
                se[k] = diff.std(ddof=1) / math.sqrt(n) if n >= 2 else np.nan
    finally:
        set_b(model, b_base)
    return ScoreRow(base_loss=float(loss_base.mean()), gains=gains, se=se)
