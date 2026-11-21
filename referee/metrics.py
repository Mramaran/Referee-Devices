"""Summary statistics for comparing arms."""
from __future__ import annotations

import numpy as np


def worst_device_loss(per_round, last_k: int = 3) -> float:
    """Mean over the last ``last_k`` rounds of the per-round max over devices."""
    x = np.asarray(per_round, dtype=float)
    return float(x[-last_k:].max(axis=1).mean())


def paired_wins(ours, theirs) -> int:
    return int(np.sum(np.asarray(ours, dtype=float) < np.asarray(theirs, dtype=float)))


def bootstrap_ci(diffs, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean."""
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
