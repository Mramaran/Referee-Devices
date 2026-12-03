"""Aggregation arms: turn K proposals into one update."""
from __future__ import annotations

import numpy as np
import torch

from referee.config import ARMS, RunConfig, full_step, rows_for_arm
from referee.mix import MixResult, min_norm_weights, solve_mix, superquantile_weights, vote_weights
from referee.propose import rescale_to_median
from referee.score import ScoreRow

__all__ = ["ARMS", "aggregate"]


def _placeholder(w: np.ndarray, n_rows: int, note: str) -> MixResult:
    return MixResult(w=w, predicted=np.full(n_rows, np.nan), objective=float("nan"),
                     used_rows=np.array([], dtype=int), note=note)


def _referee_mix(rows: list[ScoreRow | None], excess: np.ndarray, k: int,
                 cfg: RunConfig, owner=None, full: bool = False) -> MixResult:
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
    return solve_mix(excess, gains, se, cfg.lam, cfg.tail_frac, cfg.se_cut, present, owners=owner,
                     full_step=full)


def _score_table(rows: list[ScoreRow | None], k: int):
    """``gains``, ``se`` (N x K, NaN for absent rows) and ``present`` from the score rows."""
    n = len(rows)
    gains = np.full((n, k), np.nan)
    se = np.full((n, k), np.nan)
    present = np.zeros(n, dtype=bool)
    for i, row in enumerate(rows):
        if row is not None:
            gains[i] = np.asarray(row.gains, dtype=np.float64)
            se[i] = np.asarray(row.se, dtype=np.float64)
            present[i] = True
    return gains, se, present


def aggregate(arm: str, deltas: list[torch.Tensor], n_examples: list[int],
              rows: list[ScoreRow | None], excess: np.ndarray, n_trainers: int,
              cfg: RunConfig, owner=None) -> tuple[torch.Tensor, MixResult]:
    """Combine ``deltas`` into one float32 update under ``arm``.

    ``rows[i] is None`` means device i did not report this round. ``owner`` (optional)
    is the device idx of each proposal, used by the referee arms' absent-row fill rule
    (``mix.solve_mix(owners=...)``). Returns the update ``sum_k w_k delta_k`` (raw deltas
    for fedavg, median-rescaled otherwise) and the ``MixResult`` holding ``w``.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    k = len(deltas)
    if k == 0:
        raise ValueError("aggregate needs at least one proposal")
    shape = deltas[0].shape
    if any(d.shape != shape for d in deltas):
        raise ValueError("all deltas must have the same shape")

    if arm in ("fedavg", "fedprox"):
        sizes = np.asarray(n_examples, dtype=np.float64)
        if sizes.shape != (k,) or sizes.sum() <= 0:
            raise ValueError("n_examples must have one entry per delta and a positive sum")
        mixed = list(deltas)
        result = _placeholder(sizes / sizes.sum(), len(rows), arm)
        if arm == "fedprox":
            result.extra = {"mu": cfg.mu}
    elif arm == "uniform":
        mixed = rescale_to_median(deltas)
        result = _placeholder(np.full(k, 1.0 / k), len(rows), "uniform")
    elif arm == "superquantile":
        mixed = rescale_to_median(deltas)
        owners = range(k) if owner is None else owner
        losses = []
        for o in owners:
            row = rows[o] if 0 <= o < len(rows) else None
            losses.append(np.nan if row is None else row.monitor_loss)
        w, note = superquantile_weights(losses, cfg.tail_frac, cfg.lam)
        result = _placeholder(w, len(rows), "superquantile" + ("; " + note if note else ""))
    elif arm == "vote_referee":
        mixed = rescale_to_median(deltas)
        gains, se, present = _score_table(rows, k)
        result = vote_weights(gains, se, cfg.se_cut, present, owners=owner)
    elif arm == "fedmgda":
        mixed = rescale_to_median(deltas)
        flat = np.stack([d.detach().reshape(-1).to(torch.float64).cpu().numpy() for d in mixed])
        gram = flat @ flat.T
        result = _placeholder(min_norm_weights(gram), len(rows), "fedmgda")
        result.extra = {"gram": gram.tolist()}
    else:  # LP_ARMS: referee, referee_trainers_only, superquantile_referee
        mixed = rescale_to_median(deltas)
        sl = rows_for_arm(arm, n_trainers)
        result = _referee_mix(rows[sl], np.asarray(excess)[sl], k, cfg, owner,
                              full=full_step(arm))

    update = torch.zeros(shape, dtype=torch.float32, device=deltas[0].device)
    for w_k, d in zip(result.w, mixed):
        if w_k != 0:
            update += float(w_k) * d.detach().to(torch.float32)
    if arm == "fedmgda":
        nz = [float(d.norm()) for d in mixed if float(d.norm()) > 0]
        result.extra["update_norm"] = float(update.norm())
        result.extra["median_norm"] = nz[0] if nz else 0.0
    return update, result
