"""Per-round audit log of the mixing decision, with exact replay."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from referee.config import LP_ARMS, full_step, rows_for_arm
from referee.mix import MixResult, min_norm_weights, solve_mix, superquantile_weights, vote_weights


def leave_one_out(excess, gains, se, cfg, present=None, owners=None) -> np.ndarray:
    """L1 change in ``w`` when each present device is additionally marked absent."""
    excess = np.asarray(excess, dtype=float)
    n = np.asarray(gains).shape[0]
    pres = np.ones(n, dtype=bool) if present is None else np.asarray(present, dtype=bool).copy()
    kw = dict(lam=cfg.lam, tail_frac=cfg.tail_frac, se_cut=cfg.se_cut, owners=owners,
              full_step=full_step(cfg.arm))
    w_full = solve_mix(excess, gains, se, present=pres, **kw).w
    out = np.zeros(n)
    for i in range(n):
        if not pres[i]:
            continue
        p = pres.copy()
        p[i] = False
        out[i] = np.abs(w_full - solve_mix(excess, gains, se, present=p, **kw).w).sum()
    return out


def _clean(x):
    """Convert to JSON-safe plain Python; NaN and infinities become None."""
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if np.isfinite(v) else None
    return x


class AuditLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, rec: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(_clean(rec), allow_nan=False) + "\n")
            f.flush()

    def write(self, round, mix: MixResult, excess, gains, se, loo, proposer_norms, present=None,
              **extra) -> None:
        """One round's record. ``extra`` (e.g. ``owner``, ``own_weight``, ``monitor_loss``)
        is written as further keys."""
        w = np.asarray(mix.w, dtype=float)
        excess = np.asarray(excess, dtype=float)
        total = float(w.sum())
        no_update = bool(total < 1e-9)
        share = np.zeros_like(w) if no_update else w / total
        pres = np.ones(excess.shape[0], dtype=bool) if present is None else np.asarray(present, dtype=bool)
        self._append({
            "round": int(round), "w": w, "share": share, "no_update": no_update,
            "excess": excess, "gains": np.asarray(gains, dtype=float), "se": np.asarray(se, dtype=float),
            "predicted": np.asarray(mix.predicted, dtype=float), "loo": np.asarray(loo, dtype=float),
            "note": mix.note, "proposer_norms": np.asarray(proposer_norms, dtype=float),
            "present": pres, "objective": mix.objective,
            "used_rows": np.asarray(mix.used_rows, dtype=int), **extra,
        })

    def set_fields(self, round, **fields) -> None:
        """Append further keys for ``round`` (merged by ``read_audit``)."""
        self._append({"round": int(round), **fields})

    def set_realised(self, round, realised) -> None:
        """Realised gain per device: monitor-batch loss before minus after round ``round``'s
        update (NaN where either side is missing)."""
        self.set_fields(round, realised=np.asarray(realised, dtype=float))

    def set_verify(self, round, verify) -> None:
        """Verify step per device: the chosen mix scored on the round's own scoring batch
        (base loss minus the same batch's loss at the new B)."""
        self.set_fields(round, verify=np.asarray(verify, dtype=float))


def read_audit(path) -> list[dict]:
    merged: dict[int, dict] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        merged.setdefault(rec["round"], {}).update(rec)
    return [merged[r] for r in sorted(merged)]


def recompute_w(record: dict, cfg) -> np.ndarray:
    """Recompute ``w`` from an audit record: the linear program for ``LP_ARMS``, the
    superquantile weights from each proposer's ``monitor_loss`` for ``superquantile``, the
    vote from the logged ``gains``, ``se``, ``present`` and ``owner`` for ``vote_referee``,
    the min-norm weights from the logged ``gram`` for ``fedmgda``."""
    if cfg.arm == "superquantile":
        monitor = [np.nan if x is None else float(x) for x in record["monitor_loss"]]
        owner = record.get("owner")
        owners = range(len(record["w"])) if owner is None else owner
        losses = [monitor[o] if 0 <= o < len(monitor) else np.nan for o in owners]
        return superquantile_weights(losses, cfg.tail_frac, cfg.lam)[0]
    if cfg.arm == "vote_referee":
        # JSON null (non-finite on write) reads back as NaN
        gains = np.array(record["gains"], dtype=float)
        se = np.array(record["se"], dtype=float)
        present = np.asarray(record.get("present", [True] * gains.shape[0]), dtype=bool)
        return vote_weights(gains, se, cfg.se_cut, present, record.get("owner")).w
    if cfg.arm == "fedmgda":
        return min_norm_weights(record["gram"])
    if cfg.arm not in LP_ARMS:
        raise ValueError(f"cannot replay arm {cfg.arm!r}")
    excess = np.asarray(record["excess"], dtype=float)
    gains = np.asarray(record["gains"], dtype=float)
    se = np.asarray(record["se"], dtype=float)
    present = np.asarray(record.get("present", [True] * len(excess)), dtype=bool)
    owner = record.get("owner")
    sl = rows_for_arm(cfg.arm, cfg.n_trainers)
    excess, gains, se, present = excess[sl], gains[sl], se[sl], present[sl]
    return solve_mix(excess, gains, se, lam=cfg.lam, tail_frac=cfg.tail_frac,
                     se_cut=cfg.se_cut, present=present, owners=owner,
                     full_step=full_step(cfg.arm)).w
