"""Stalling check on dev seeds 200-201: share of rounds where the mix applied no update.

Plan rule: a referee share above 0.30 means the one-standard-error cut rejects real gains
because the scoring batch is too small, so double ``--score-batch`` (64 -> 128 -> 256) and
rerun. ``se_cut``, ``lam`` and ``tail_frac`` are never touched.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from referee.audit import read_audit  # noqa: E402
from referee.config import RunConfig  # noqa: E402


def _load_pilot():
    spec = importlib.util.spec_from_file_location("_pilot_for_stall", Path(__file__).resolve().parent / "pilot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pilot = _load_pilot()
run_is_complete = pilot.run_is_complete
ARMS = ("referee", "uniform")

DEV_SEEDS = {200, 201}
THRESHOLD = 0.30


def no_update_share(run_dir) -> float:
    recs = read_audit(Path(run_dir) / "audit.jsonl")
    return sum(bool(r["no_update"]) for r in recs) / len(recs)


def _csv(s):
    return [x.strip() for x in s.split(",") if x.strip()]


def stall_config(arm, seed, score_batch, out_dir) -> RunConfig:
    return RunConfig(name=f"stall/{arm}_s{seed}_sb{score_batch}", seed=seed, arm=arm, n_trainers=4,
                     n_infer_only=4, score_batch=score_batch, out_dir=str(out_dir))


def val_sizes(cfg, base_factory=None) -> list[int]:
    """Validation rows held by each device under this config's partition."""
    from referee.data import split_device
    from referee.engine import _load_partition

    _, _, parts, _ = _load_partition(cfg, base_factory)
    return [len(split_device(part, cfg.seed + i)["val"]) for i, part in enumerate(parts)]


def main(argv=None, base_factory=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=lambda s: [int(x) for x in _csv(s)], default=[200, 201])
    p.add_argument("--arms", type=_csv, default=list(ARMS))
    p.add_argument("--score-batch", type=int, default=64)
    p.add_argument("--out-dir", default="runs")
    a = p.parse_args(argv)
    bad = [s for s in a.seeds if s not in DEV_SEEDS]
    if bad:
        raise SystemExit(f"refusing seeds {bad}: the stalling check uses dev seeds 200 and 201 only")
    badarm = [x for x in a.arms if x not in ARMS]
    if badarm:
        raise SystemExit(f"unknown arms {badarm}; choose from {list(ARMS)}")
    if a.score_batch < 1:
        raise SystemExit("--score-batch must be positive")
    out_dir = pilot.resolve_out_dir(a.out_dir)
    print(f"out dir: {out_dir}")
    from referee.engine import run

    shares, vals = {}, {}
    for s in a.seeds:
        for arm in a.arms:
            cfg = stall_config(arm, s, a.score_batch, out_dir)
            d = Path(cfg.out_dir) / cfg.name
            cp = d / "config.json"
            if cp.exists():
                old = {k: v for k, v in json.loads(cp.read_text()).items() if k != "out_dir"}
                keys = pilot.diff_keys(old, pilot.cfg_dict(cfg))
                if keys:
                    raise SystemExit(f"refusing: {cp} differs from the config to run in {keys}")
            if run_is_complete(d, cfg):
                print(f"skip (complete): {cfg.name}")
            else:
                run(cfg, base_factory)
            shares[(arm, s)] = no_update_share(d)
            vals[(arm, s)] = val_sizes(cfg, base_factory)
    print(f"{'arm':>24} {'seed':>5} {'no-update share':>16}")
    for (arm, s), v in shares.items():
        print(f"{arm:>24} {s:>5} {v:>16.3f}")
    limited = False
    for (arm, s), vs in vals.items():
        eff = [min(a.score_batch, n) for n in vs]
        print(f"  {arm} s{s}: val sizes {vs}; effective scoring batch {eff}")
        limited |= any(n < a.score_batch for n in vs)
    ref = [v for (arm, _), v in shares.items() if arm == "referee"]
    if ref:
        m = max(ref)
        if m > THRESHOLD:
            print(f"max referee no-update share: {m:.3f} -> double score_batch and rerun")
            if limited:
                print("NOTE: some devices hold fewer validation rows than score_batch, so their effective "
                      "batch is their whole validation set; doubling score_batch cannot shrink their "
                      "standard error. Do not change the partition or other hyperparameters.")
        else:
            print(f"max referee no-update share: {m:.3f} -> OK at score_batch={a.score_batch}: set "
                  f"RunConfig.score_batch = {a.score_batch} in referee/config.py (if not already), "
                  "commit, then make the freeze commit")
    return shares


if __name__ == "__main__":
    main()
