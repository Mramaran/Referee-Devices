"""Paired scoring of proposals on a shared batch."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from referee.model import label_loss, set_b


# Gain reported for a proposal whose loss is non-finite while the base loss is finite
# (e.g. fp16 overflow on a 4-bit referee): a large finite harm, in nats, with se 0.
HARM_SENTINEL = -1e3


@dataclass
class ScoreRow:
    base_loss: float
    gains: np.ndarray  # float64, length K
    se: np.ndarray     # float64, length K
    monitor_loss: float = float("nan")  # mean loss on the device's fixed monitor batch at B


def score_proposals(model, b_global: torch.Tensor, deltas: list[torch.Tensor], batch: dict,
                    label_ids: list[int], own_idx=None) -> ScoreRow:
    """Score each proposal by the paired per-example loss reduction vs ``b_global``.

    ``gains[k] = mean(loss_base - loss_k)`` and
    ``se[k] = std(loss_base - loss_k, ddof=1) / sqrt(n)``. ``own_idx`` (one index or
    several) gets gain 0 and se 0 with no forward pass. With n < 2 examples the se is NaN (callers drop
    non-finite rows). If every base loss is finite but a proposal's loss is not, that
    proposal gets ``gains[k] = HARM_SENTINEL`` and se 0 (the row is kept). The model is
    restored to ``b_global`` afterwards.
    """
    k_total = len(deltas)
    gains = np.zeros(k_total, dtype=np.float64)
    se = np.zeros(k_total, dtype=np.float64)
    b_base = b_global.detach().clone()
    own = set() if own_idx is None else ({int(own_idx)} if np.isscalar(own_idx) else {int(j) for j in own_idx})
    try:
        with torch.no_grad():
            set_b(model, b_base)
            loss_base = label_loss(model, batch, label_ids).detach().double().cpu().numpy()
            n = loss_base.shape[0]
            base_finite = bool(np.isfinite(loss_base).all())
            for k, delta in enumerate(deltas):
                if k in own:
                    continue
                set_b(model, b_base + delta)
                loss_k = label_loss(model, batch, label_ids).detach().double().cpu().numpy()
                if base_finite and not np.isfinite(loss_k).all():
                    gains[k], se[k] = HARM_SENTINEL, 0.0
                    continue
                diff = loss_base - loss_k
                gains[k] = diff.mean()
                se[k] = diff.std(ddof=1) / math.sqrt(n) if n >= 2 else np.nan
    finally:
        set_b(model, b_base)
    return ScoreRow(base_loss=float(loss_base.mean()), gains=gains, se=se)
