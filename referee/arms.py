"""Aggregation arms: turn K proposals into one update."""
from __future__ import annotations

import numpy as np
import torch

from referee.config import ARMS, RunConfig, rows_for_arm
from referee.mix import MixResult, solve_mix
from referee.propose import expand_scales, rescale_to_median
from referee.score import ScoreRow

__all__ = ["ARMS", "aggregate"]


def _placeholder(w: np.ndarray, n_rows: int, note: str) -> MixResult:
    return MixResult(w=w, predicted=np.full(n_rows, np.nan), objective=float("nan"),
                     used_rows=np.array([], dtype=int), note=note)


def _referee_mix(rows: list[ScoreRow | None], excess: np.ndarray, k: int,
                 cfg: RunConfig, owner=None) -> MixResult:
    n = len(rows)
    excess = np.asarray(excess, dtype=np.float64).reshape(-1)
    if excess.shape[0] != n:
        raise ValueError(f"excess has length {excess.shape[0]}, expected {n}")
    gains = np.full((n, k), np.nan)
    se = np.full((n, k), np.nan)
    present = np.zeros(n, dtype=bool)
    for i, row in enumerate(rows):
        if row is not None:
            gains[i] = np.asarray(row.gains, dtype=np.float64)
            se[i] = np.asarray(row.se, dtype=np.float64)
            present[i] = True
    return solve_mix(excess, gains, se, cfg.lam, cfg.tail_frac, cfg.se_cut, present, owners=owner)


def aggregate(arm: str, deltas: list[torch.Tensor], n_examples: list[int],
              rows: list[ScoreRow | None], excess: np.ndarray, n_trainers: int,
              cfg: RunConfig, owner=None, scales=(1.0,)) -> tuple[torch.Tensor, MixResult]:
    """Combine ``deltas`` into one float32 update under ``arm``.

    ``rows[i] is None`` means device i did not report this round. ``owner`` (optional)
    is the device idx of each proposal, used by the referee arms' absent-row fill rule
    (``mix.solve_mix(owners=...)``). Returns the update ``sum_k w_k delta_k`` (raw deltas
    for fedavg, median-rescaled otherwise) and the ``MixResult`` holding ``w``.

    ``scales`` (referee arms only): the step ladder. Every rescaled proposal enters the
    mix once per scale (columns ordered proposal by proposal, ``propose.expand_scales``);
    ``rows`` and ``owner`` then have one entry per column and ``w`` one weight per column.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    k = len(deltas)
    if k == 0:
        raise ValueError("aggregate needs at least one proposal")
    shape = deltas[0].shape
    if any(d.shape != shape for d in deltas):
        raise ValueError("all deltas must have the same shape")

    if arm == "fedavg":
        sizes = np.asarray(n_examples, dtype=np.float64)
        if sizes.shape != (k,) or sizes.sum() <= 0:
            raise ValueError("n_examples must have one entry per delta and a positive sum")
        mixed = list(deltas)
        result = _placeholder(sizes / sizes.sum(), len(rows), "fedavg")
    elif arm == "uniform":
        mixed = rescale_to_median(deltas)
        result = _placeholder(np.full(k, 1.0 / k), len(rows), "uniform")
    else:  # referee, referee_trainers_only
        mixed = expand_scales(rescale_to_median(deltas), scales)
        k = len(mixed)
        sl = rows_for_arm(arm, n_trainers)
        result = _referee_mix(rows[sl], np.asarray(excess)[sl], k, cfg, owner)

    update = torch.zeros(shape, dtype=torch.float32, device=deltas[0].device)
    for w_k, d in zip(result.w, mixed):
        if w_k != 0:
            update += float(w_k) * d.detach().to(torch.float32)
    return update, result
