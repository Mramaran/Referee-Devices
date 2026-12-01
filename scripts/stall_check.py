"""Stalling check on dev seeds 200-201: share of rounds where the mix applied no update.

Plan rule: a referee share above 0.30 means the one-standard-error cut rejects real gains
because the scoring batch is too small, so double ``--score-batch`` along the ladder
64 -> 128 -> 256 and rerun; the ladder stops at 256. Each device's standard error shrinks
only while its validation split is larger than the scoring batch, so the script prints, per
device, the factor by which the next doubling divides its standard error, and which devices
were in the protected worst-off quarter in no-update rounds. If the share is still above
0.30 at 256, or no such tail device would gain from doubling, the lever is exhausted.
``se_cut``, ``lam`` and ``tail_frac`` are never touched.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from referee import seeds  # noqa: E402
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

DEV_SEEDS = set(seeds.DEV)
THRESHOLD = 0.30
LADDER = (64, 128, 256)
EXHAUSTED = ("lever exhausted: record the share in docs/midway/notes.md and raise it with the team "
             "before the freeze")


def no_update_share(run_dir) -> float:
    recs = read_audit(Path(run_dir) / "audit.jsonl")
    return sum(bool(r["no_update"]) for r in recs) / len(recs)


def _csv(s):
    return [x.strip() for x in s.split(",") if x.strip()]


def stall_config(arm, seed, score_batch, out_dir, step_scales="1") -> RunConfig:
    """The uniform arm never reads scores, so it always runs without the step ladder and
    keeps its name (an earlier uniform run is reused)."""
    ladder = arm != "uniform" and step_scales != "1"
    name = f"stall/{arm}_s{seed}_sb{score_batch}" + ("_ladder" + step_scales.replace(",", "-") if ladder else "")
    return RunConfig(name=name, seed=seed, arm=arm, n_trainers=4, n_infer_only=4,
                     score_batch=score_batch, step_scales=step_scales if ladder else "1",
                     out_dir=str(out_dir))


def val_sizes(cfg, base_factory=None) -> list[int]:
    """Validation rows held by each device under this config's partition, from the labels
    only (nothing is tokenised)."""
    from referee.data import partition, split_device, train_labels

    if base_factory is not None:
        labels = np.asarray(base_factory.data(cfg)[0]["label"])
    else:
        labels = train_labels(cfg)
    parts = partition(labels, cfg.n_devices, cfg.dirichlet_alpha, cfg.big_share, cfg.seed)
    return [len(split_device(part, cfg.seed + i)["val"]) for i, part in enumerate(parts)]


def se_gain(score_batch: int, n_val: int) -> float:
    """Factor by which doubling score_batch divides a device's standard error."""
    return math.sqrt(min(2 * score_batch, n_val) / min(score_batch, n_val))


def tail_devices(run_dir, tail_frac: float) -> collections.Counter:
    """How often each device was in the worst-off quarter (highest excess) in rounds where
    the mix applied no update."""
    out: collections.Counter = collections.Counter()
    for rec in read_audit(Path(run_dir) / "audit.jsonl"):
        if not rec.get("no_update"):
            continue
        ex = np.array([np.nan if x is None else x for x in rec["excess"]], dtype=float)
        k = max(1, math.ceil(tail_frac * len(ex)))
        order = np.argsort(np.where(np.isnan(ex), -np.inf, ex))[::-1][:k]
        out.update(int(i) for i in order)
    return out


def next_step(share: float, score_batch: int, sizes: dict, tails: collections.Counter,
              agreement_min: int | None = None, agreement_failed: bool = False) -> str:
    """What to do after a stall check at ``score_batch``. ``sizes``: seed -> val sizes;
    ``tails``: (seed, device) -> no-update rounds in which the device was in the worst-off
    quarter; ``agreement_failed``: agreement records exist but none passed for 4bit."""
    if share <= THRESHOLD:
        freeze = max(score_batch, agreement_min) if agreement_min else score_batch
        if agreement_min:
            agree = f"agreement-check minimum {agreement_min}"
        elif agreement_failed:
            agree = "agreement check never passed for 4bit: set infer_quant='8bit'"
        else:
            agree = "agreement-check minimum: none recorded yet in docs/midway/agreement_sb*.json"
        return (f"OK at score_batch={score_batch}: freeze score_batch = max(stall-check value "
                f"{score_batch}, {agree}) = {freeze} in referee/config.py (if not already), commit, "
                "then make the freeze commit")
    if score_batch >= LADDER[-1]:
        return f"still above {THRESHOLD} at score_batch={score_batch} (end of the ladder): {EXHAUSTED}"
    gains = any(se_gain(score_batch, sizes[s][i]) > 1.0 for s, i in tails)
    if tails and not gains:
        return (f"no device in the worst-off quarter of the no-update rounds would gain from doubling "
                f"(their validation splits are <= {score_batch} rows): {EXHAUSTED}")
    nxt = min([x for x in LADDER if x > score_batch] or [2 * score_batch])
    return f"double score_batch: rerun with --score-batch {nxt}"


def main(argv=None, base_factory=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=lambda s: [int(x) for x in _csv(s)], default=[200, 201])
    p.add_argument("--arms", type=_csv, default=list(ARMS))
    p.add_argument("--score-batch", type=int, default=64)
    p.add_argument("--step-scales", default="1",
                   help="step ladder for the referee arm, e.g. 1,0.5,0.25 (default: full size only)")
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

    shares, vals, tails = {}, {}, collections.Counter()
    for s in a.seeds:
        sizes = None
        for arm in a.arms:
            cfg = stall_config(arm, s, a.score_batch, out_dir, a.step_scales)
            d = Path(cfg.out_dir) / cfg.name
            cp = d / "config.json"
            if cp.exists():
                old = {k: v for k, v in json.loads(cp.read_text()).items() if k != "out_dir"}
                old.setdefault("step_scales", "1")   # runs made before the step ladder existed
                keys = pilot.diff_keys(old, pilot.cfg_dict(cfg))
                if keys:
                    raise SystemExit(f"refusing: {cp} differs from the config to run in {keys}")
            if run_is_complete(d, cfg):
                print(f"skip (complete): {cfg.name}")
            else:
                run(cfg, base_factory)
            shares[(arm, s)] = no_update_share(d)
            if arm == "referee":
                tails.update({(s, i): c for i, c in tail_devices(d, cfg.tail_frac).items()})
            if sizes is None:   # same partition for every arm and score_batch of a seed
                sizes = val_sizes(cfg, base_factory)
        vals[s] = sizes
    print(f"{'arm':>24} {'seed':>5} {'no-update share':>16}")
    for (arm, s), v in shares.items():
        print(f"{arm:>24} {s:>5} {v:>16.3f}")
    for s, vs in vals.items():
        eff = [min(a.score_batch, n) for n in vs]
        print(f"  s{s}: val sizes {vs}; effective scoring batch {eff}")
        print(f"  s{s}: next doubling divides each device's standard error by "
              + ", ".join(f"dev {i}: {se_gain(a.score_batch, n):.2f}" for i, n in enumerate(vs)))
    if tails:
        print("worst-off quarter in no-update rounds (seed/device: rounds): "
              + ", ".join(f"s{s}/dev {i}: {c}" for (s, i), c in sorted(tails.items())))
    ref = [v for (arm, _), v in shares.items() if arm == "referee"]
    if ref:
        m = max(ref)
        records = pilot.agreement_records()
        n = pilot.agreement_minimum(records)
        step = next_step(m, a.score_batch, vals, tails, n,
                         agreement_failed=bool(records) and n is None)
        print(f"max referee no-update share: {m:.3f} -> {step}")
    return shares


if __name__ == "__main__":
    main()
