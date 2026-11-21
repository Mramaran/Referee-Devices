"""Stalling check on dev seeds 200-201: share of rounds where the mix applied no update.

Plan rule: a referee share above 0.30 means the one-standard-error cut rejects real gains
because the scoring batch is too small, so double ``--score-batch`` (64 -> 128 -> 256) and
rerun. ``se_cut``, ``lam`` and ``tail_frac`` are never touched.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from referee.audit import read_audit  # noqa: E402
from referee.config import RunConfig  # noqa: E402
from pilot import run_is_complete  # noqa: E402

DEV_SEEDS = {200, 201}
THRESHOLD = 0.30


def no_update_share(run_dir) -> float:
    recs = read_audit(Path(run_dir) / "audit.jsonl")
    return sum(bool(r["no_update"]) for r in recs) / len(recs)


def _csv(s):
    return [x.strip() for x in s.split(",") if x.strip()]


def main(argv=None, base_factory=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=lambda s: [int(x) for x in _csv(s)], default=[200, 201])
    p.add_argument("--arms", type=_csv, default=["referee", "uniform"])
    p.add_argument("--score-batch", type=int, default=64)
    p.add_argument("--out-dir", default="runs")
    a = p.parse_args(argv)
    bad = [s for s in a.seeds if s not in DEV_SEEDS]
    if bad:
        raise SystemExit(f"refusing seeds {bad}: the stalling check uses dev seeds 200 and 201 only")
    from referee.engine import run

    shares = {}
    for s in a.seeds:
        for arm in a.arms:
            cfg = RunConfig(name=f"stall/{arm}_s{s}_sb{a.score_batch}", seed=s, arm=arm, n_trainers=4,
                            n_infer_only=4, score_batch=a.score_batch, out_dir=a.out_dir)
            d = Path(cfg.out_dir) / cfg.name
            if run_is_complete(d, cfg):
                print(f"skip (complete): {cfg.name}")
            else:
                run(cfg, base_factory)
            shares[(arm, s)] = no_update_share(d)
    print(f"{'arm':>24} {'seed':>5} {'no-update share':>16}")
    for (arm, s), v in shares.items():
        print(f"{arm:>24} {s:>5} {v:>16.3f}")
    ref = [v for (arm, _), v in shares.items() if arm == "referee"]
    if ref:
        m = max(ref)
        print(f"max referee no-update share: {m:.3f} -> "
              + ("double score_batch and rerun" if m > THRESHOLD else "OK"))
    return shares


if __name__ == "__main__":
    main()
