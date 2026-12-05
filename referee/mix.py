"""The mixing program: choose proposal weights that protect the worst-off devices."""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class MixResult:
    w: np.ndarray          # float64, length K
    predicted: np.ndarray  # float64, length N; w . gains[i] for present kept rows, NaN otherwise
    objective: float       # full objective value at the returned (clipped) w, NaN when no LP was solved
    used_rows: np.ndarray  # int, row indices that entered the LP
    note: str
    extra: dict | None = None  # arm-specific audit keys, written as-is to the audit record


def _result(w, n_rows, note, objective=np.nan, used_rows=None, predicted=None) -> MixResult:
    return MixResult(
        w=np.asarray(w, dtype=np.float64),
        predicted=np.full(n_rows, np.nan) if predicted is None else predicted,
        objective=float(objective),
        used_rows=np.array([], dtype=int) if used_rows is None else used_rows,
        note=note,
    )


def _fallback(k, n_rows, notes, full_step, used_rows=None) -> MixResult:
    """Early exit of ``solve_mix``: ``w = 0`` (no update), or even weights under ``full_step``."""
    if full_step:
        notes = [*notes, "even weights"]
        return _result(np.full(k, 1.0 / k), n_rows, "; ".join(notes), used_rows=used_rows)
    return _result(np.zeros(k), n_rows, "; ".join(notes), used_rows=used_rows)


def objective_at(w: np.ndarray, c: np.ndarray, excess: np.ndarray, lam: float,
                 tail_frac: float) -> float:
    """``min_t [t + (1/(tail_frac n)) sum_i max(p_i - t, 0)] + lam mean(p)`` with
    ``p = excess - c @ w`` (the LP objective, evaluated exactly at ``w``)."""
    p = np.asarray(excess, dtype=np.float64) - np.asarray(c, dtype=np.float64) @ np.asarray(w, dtype=np.float64)
    n = p.size
    # the CVaR term is convex piecewise linear in t with breakpoints at the p_i
    cvar = (p + np.maximum(p[None, :] - p[:, None], 0.0).sum(axis=1) / (tail_frac * n)).min()
    return float(cvar + lam * p.mean())


def _fill_scores(c: np.ndarray, kept: np.ndarray, owners) -> np.ndarray:
    """Per-proposal score given to an absent row: the minimum ``c`` over present rows.

    With ``owners`` (row index of each proposal's owner), the owner's own entry (the
    Decision 4 placeholder 0, not a score) is left out of that proposal's minimum unless
    the owner is the only present row.
    """
    if owners is None:
        return c[kept].min(axis=0)
    owners = np.asarray(owners, dtype=np.int64).reshape(-1)
    if owners.shape[0] != c.shape[1]:
        raise ValueError(f"owners has length {owners.shape[0]}, expected {c.shape[1]}")
    rows = np.arange(c.shape[0])
    fill = np.empty(c.shape[1])
    for k, o in enumerate(owners):
        others = kept & (rows != o)
        fill[k] = c[others if others.any() else kept, k].min()
    return fill


def solve_mix(excess: np.ndarray, gains: np.ndarray, se: np.ndarray, lam: float = 1.0,
              tail_frac: float = 0.25, se_cut: float = 1.0,
              present: np.ndarray | None = None, owners=None,
              full_step: bool = False) -> MixResult:
    """Solve for mixing weights ``w`` over K proposals scored by N devices.

    With ``c = gains - se_cut * se`` and ``p_i = excess_i - sum_k w_k c_ik`` over the n rows
    used, minimise ``t + (1/(tail_frac n)) sum_i u_i + lam (1/n) sum_i p_i`` subject to
    ``u_i >= p_i - t``, ``u_i >= 0``, ``w >= 0``, ``sum(w) <= 1``.

    Rows, in order: a present row with any non-finite gain, se or excess is dropped; an
    absent row takes, per proposal, the minimum ``c`` over the remaining present rows and
    keeps its own ``excess`` (dropped if that is non-finite); with no present row left the
    result is ``w = 0``. Absent rows' gains and se are never read. ``owners`` (optional,
    one row index per proposal, or -1 for none) keeps each proposal's owner row out of that
    proposal's fill minimum (see ``_fill_scores``); ``None`` keeps the plain column minimum.
    ``objective`` is evaluated at the returned (clipped) ``w``.

    With ``full_step`` the program has ``sum(w) = 1`` instead of ``<= 1``, and the two
    early exits (no present row, solver failure) return even weights ``1/K`` instead of
    ``w = 0``, with a note ending in "even weights".
    """
    gains = np.asarray(gains, dtype=np.float64)
    se = np.asarray(se, dtype=np.float64)
    excess = np.asarray(excess, dtype=np.float64).reshape(-1)
    if gains.ndim != 2 or se.shape != gains.shape:
        raise ValueError(f"gains and se must be equal N x K arrays, got {gains.shape} and {se.shape}")
    n_rows, k = gains.shape
    if excess.shape[0] != n_rows:
        raise ValueError(f"excess has length {excess.shape[0]}, expected {n_rows}")
    if not 0 < tail_frac <= 1:
        raise ValueError(f"tail_frac must be in (0, 1], got {tail_frac}")
    present = np.ones(n_rows, dtype=bool) if present is None else np.asarray(present, dtype=bool)
    if present.shape != (n_rows,):
        raise ValueError(f"present has shape {present.shape}, expected ({n_rows},)")

    if k == 0:
        return _result(np.zeros(0), n_rows, "no proposals")

    notes = []
    finite = np.isfinite(gains).all(axis=1) & np.isfinite(se).all(axis=1) & np.isfinite(excess)
    kept = present & finite
    dropped = np.flatnonzero(present & ~finite)
    if dropped.size:
        notes.append(f"dropped non-finite rows: {dropped.tolist()}")
    if not kept.any():
        notes.append("no referees present")
        return _fallback(k, n_rows, notes, full_step)

    with np.errstate(invalid="ignore"):
        c_all = np.where(kept[:, None], gains - se_cut * se, np.nan)
    fill = _fill_scores(c_all, kept, owners)
    absent = ~present
    absent_bad = np.flatnonzero(absent & ~np.isfinite(excess))
    if absent_bad.size:
        notes.append(f"dropped absent rows with non-finite excess: {absent_bad.tolist()}")
    filled = absent & np.isfinite(excess)

    used = np.flatnonzero(kept | filled)
    c = np.empty((used.size, k))
    for j, i in enumerate(used):
        c[j] = gains[i] - se_cut * se[i] if kept[i] else fill
    e = excess[used]
    n = used.size

    # x = [w (k), t (1), u (n)]; the constant lam/n * sum(e) is added back after solving.
    cost = np.concatenate([-(lam / n) * c.sum(axis=0), [1.0], np.full(n, 1.0 / (tail_frac * n))])
    a_ub = np.zeros((n + 1, k + 1 + n))
    a_ub[:n, :k] = -c
    a_ub[:n, k] = -1.0
    a_ub[:n, k + 1:] = -np.eye(n)
    a_ub[n, :k] = 1.0
    b_ub = np.concatenate([-e, [1.0]])
    bounds = [(0, None)] * k + [(None, None)] + [(0, None)] * n
    eq = {}
    if full_step:
        a_eq = np.zeros((1, k + 1 + n))
        a_eq[0, :k] = 1.0
        eq = dict(A_eq=a_eq, b_eq=[1.0])
    res = linprog(cost, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs", **eq)
    if not res.success:
        notes.append(f"solver failed: {res.message}")
        return _fallback(k, n_rows, notes, full_step, used_rows=used)

    w = np.clip(res.x[:k], 0.0, None)
    if w.sum() > 1 or (full_step and w.sum() > 0):
        w = w / w.sum()
    elif full_step:
        notes.append("solver returned w = 0; even weights")
        w = np.full(k, 1.0 / k)
    predicted = np.full(n_rows, np.nan)
    predicted[kept] = gains[kept] @ w
    objective = objective_at(w, c, e, lam, tail_frac)
    return _result(w, n_rows, "; ".join(notes), objective=objective, used_rows=used,
                   predicted=predicted)


def vote_weights(gains: np.ndarray, se: np.ndarray, se_cut: float = 1.0,
                 present: np.ndarray | None = None, owners=None) -> MixResult:
    """Accept/reject-only referees (arm ``vote_referee``).

    Row i votes yes on proposal k when ``gains[i,k] - se_cut * se[i,k] > 0``. The voters
    for proposal k are the rows that are present, have an all-finite ``gains`` and ``se``
    row, and are not proposal k's owner (``owners``: device row index per proposal, -1 for
    none; ``None`` excludes no row). Proposal k is accepted when ``2 * yes_k > voters_k``.
    Accepted proposals share the weight equally; with none accepted, the proposals with the
    highest yes count share it (forced full step). ``predicted`` and ``objective`` are
    placeholders; ``used_rows`` are the voting-eligible rows.
    """
    gains = np.asarray(gains, dtype=np.float64)
    se = np.asarray(se, dtype=np.float64)
    if gains.ndim != 2 or se.shape != gains.shape:
        raise ValueError(f"gains and se must be equal N x K arrays, got {gains.shape} and {se.shape}")
    n_rows, k = gains.shape
    present = np.ones(n_rows, dtype=bool) if present is None else np.asarray(present, dtype=bool)
    if present.shape != (n_rows,):
        raise ValueError(f"present has shape {present.shape}, expected ({n_rows},)")
    if owners is None:
        owners = np.full(k, -1, dtype=np.int64)
    else:
        owners = np.asarray(owners, dtype=np.int64).reshape(-1)
        if owners.shape[0] != k:
            raise ValueError(f"owners has length {owners.shape[0]}, expected {k}")
    if k == 0:
        return _result(np.zeros(0), n_rows, "no proposals")

    eligible = present & np.isfinite(gains).all(axis=1) & np.isfinite(se).all(axis=1)
    used = np.flatnonzero(eligible)
    rows = np.arange(n_rows)
    yes = np.zeros(k, dtype=np.int64)
    voters = np.zeros(k, dtype=np.int64)
    for j, o in enumerate(owners):
        vote = eligible & (rows != o)
        voters[j] = int(vote.sum())
        yes[j] = int((gains[vote, j] - se_cut * se[vote, j] > 0).sum())
    accepted = 2 * yes > voters
    forced = not accepted.any()
    chosen = (yes == yes.max()) if forced else accepted
    w = chosen / chosen.sum()
    return MixResult(w=w.astype(np.float64), predicted=np.full(n_rows, np.nan),
                     objective=float("nan"), used_rows=used,
                     note="vote; none accepted; top-voted" if forced else "vote",
                     extra={"votes_yes": yes.tolist(), "voters": voters.tolist(),
                            "accepted": accepted.tolist(), "forced": bool(forced)})


def superquantile_weights(losses, tail_frac: float = 0.25,
                          lam: float = 1.0) -> tuple[np.ndarray, str]:
    """Superquantile weights over K proposals from each proposer's own loss.

    The worst ``tail_frac`` of the proposers with a finite loss, by equal mass (the boundary
    proposer taken fractionally), get tail weight; ties rank by lower index first. The
    result is ``(tail + lam * even) / (1 + lam)``, summing to 1. A proposer with unknown
    loss (NaN or None) gets only its even share; with no finite loss at all the weights are
    even and the note says so.
    """
    if not 0 < tail_frac <= 1:
        raise ValueError(f"tail_frac must be in (0, 1], got {tail_frac}")
    vals = np.array([np.nan if x is None else float(x) for x in losses], dtype=np.float64)
    k = vals.size
    if k == 0:
        return np.zeros(0), "no proposals"
    even = np.full(k, 1.0 / k)
    known = [i for i in np.flatnonzero(np.isfinite(vals))]
    if not known:
        return even, "no finite trainer loss; even weights"
    known.sort(key=lambda i: (-vals[i], i))
    m = len(known)
    tail = np.zeros(k)
    left = tail_frac
    for i in known:
        if left <= 1e-12:
            break
        take = min(1.0 / m, left)
        tail[i] = take / tail_frac
        left -= take
    w = (tail + lam * even) / (1 + lam)
    return w / w.sum(), ""


def min_norm_weights(gram) -> np.ndarray:
    """``argmin_w w^T G w`` over ``w >= 0``, ``sum(w) = 1``, exact by enumerating supports.

    Proposals with ``G[i, i] = 0`` (zero-length deltas) get weight 0; if all are zero the
    weights are even. Ties go to the first support in order of size, then lexicographic.
    """
    g = np.asarray(gram, dtype=np.float64)
    k = g.shape[0]
    live = [i for i in range(k) if g[i, i] > 0]
    if not live:
        return np.full(k, 1.0 / k)
    g = g / g.diagonal().max()          # weights are scale-invariant; keeps lstsq and the tie threshold relative
    best_w, best_v = None, np.inf
    for size in range(1, len(live) + 1):
        for s in itertools.combinations(live, size):          # fixed order: by size, then lexicographic
            m = len(s)
            kkt = np.zeros((m + 1, m + 1))
            kkt[:m, :m] = 2 * g[np.ix_(s, s)]
            kkt[:m, m] = kkt[m, :m] = 1.0
            sol = np.linalg.lstsq(kkt, np.r_[np.zeros(m), 1.0], rcond=None)[0][:m]
            if (sol < -1e-12).any() or abs(sol.sum() - 1) > 1e-9:
                continue
            sol = np.clip(sol, 0.0, None); sol /= sol.sum()
            w = np.zeros(k); w[list(s)] = sol
            v = float(w @ g @ w)
            if v < best_v - 1e-15:
                best_w, best_v = w, v
    if best_w is None:
        raise ValueError("min_norm_weights: no feasible support found (non-finite or invalid Gram matrix?)")
    return best_w

