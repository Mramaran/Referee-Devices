"""Dev-seed bake-off between the two superquantile fallback arms (seeds 200-201 only).

Runs ``superquantile`` (A), ``superquantile_referee`` (B) and ``uniform`` with the pilot's
frozen settings, measures each run's worst-device test loss (mean of the last 3 rounds) and
applies the selection rule fixed in the design before any run: B is chosen only if it is
strictly lower than A on both seeds; in every other case A. Uniform is printed for context.
Finished runs are skipped, so an interrupted bake-off restarts with the same command.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from referee import seeds  # noqa: E402
from referee.config import RunConfig  # noqa: E402


def _load_pilot():
    spec = importlib.util.spec_from_file_location("_pilot_for_bakeoff", Path(__file__).resolve().parent / "pilot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pilot = _load_pilot()

A, B = "superquantile", "superquantile_referee"
ARMS = (A, B, "uniform")
DEV_SEEDS = tuple(seeds.DEV)
# the pilot's frozen config; everything else is the RunConfig default
SETTINGS = dict(n_trainers=4, n_infer_only=4, rounds=30, lr=1e-4, score_batch=256, infer_quant="4bit")


def bakeoff_config(seed: int, arm: str, out_dir) -> RunConfig:
    return RunConfig(name=f"bakeoff/{arm}_s{seed}", seed=seed, arm=arm, out_dir=str(out_dir), **SETTINGS)


def choose(worst: dict[str, list[float]]) -> dict:
    """Apply the selection rule to worst-device losses (one per seed, per arm)."""
    for arm in ARMS:
        for i, v in enumerate(worst[arm]):
            if not (isinstance(v, (int, float)) and math.isfinite(v)):
                raise SystemExit(f"refusing to choose: {arm} has a non-finite worst-device loss ({v}) "
                                 f"on seed position {i}")
    n = len(worst[A])
    if any(len(worst[arm]) != n for arm in ARMS):
        raise SystemExit("refusing to choose: arms have different numbers of seeds")
    b_lower_on = sum(b < a for a, b in zip(worst[A], worst[B]))
    chosen = B if n > 0 and b_lower_on == n else A
    worse = n > 0 and all(c > u for c, u in zip(worst[chosen], worst["uniform"]))
    return {"chosen": chosen, "b_lower_on": int(b_lower_on), "worse_than_uniform_on_both": bool(worse)}


def _csv_ints(s):
    return [int(x) for x in s.split(",") if x.strip()]


def _check_dir(d: Path, cfg: RunConfig) -> None:
    cp = d / "config.json"
    if cp.exists():
        old = {k: v for k, v in pilot.read_json(cp, f"run {cfg.name} config.json").items() if k != "out_dir"}
        keys = pilot.diff_keys(old, pilot.cfg_dict(cfg))
        if keys:
            raise SystemExit(f"refusing: {cp} differs from the bake-off config in {keys}")


def _worst(d: Path, cfg: RunConfig) -> float:
    try:
        v = float(pilot.worst_loss_of(d))
    except (TypeError, ValueError, KeyError) as e:
        raise SystemExit(f"refusing to choose: cannot read the worst-device loss of {cfg.name} ({e})")
    if not math.isfinite(v):
        raise SystemExit(f"refusing to choose: {cfg.name} has a non-finite worst-device loss ({v}); "
                         "the run diverged")
    return v


def _wall(d: Path):
    try:
        return float(json.loads((d / "run_summary.json").read_text())["wall_seconds"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def main(argv=None, base_factory=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=_csv_ints, default=list(DEV_SEEDS))
    p.add_argument("--out-dir", default="runs")
    a = p.parse_args(argv)
    bad = [s for s in a.seeds if s not in DEV_SEEDS]
    if bad or not a.seeds:
        raise SystemExit(f"refusing seeds {bad or a.seeds}: the bake-off uses dev seeds "
                         f"{', '.join(map(str, DEV_SEEDS))} only")
    if len(set(a.seeds)) != len(a.seeds):
        raise SystemExit(f"refusing seeds {a.seeds}: a seed is listed twice")
    out_dir = pilot.resolve_out_dir(a.out_dir)
    print(f"out dir: {out_dir}")

    cfgs = {(s, arm): bakeoff_config(s, arm, out_dir) for s in a.seeds for arm in ARMS}
    for cfg in cfgs.values():          # refuse changed settings before spending any GPU time
        _check_dir(Path(cfg.out_dir) / cfg.name, cfg)

    from referee.engine import run

    worst = {arm: [] for arm in ARMS}
    wall = {}
    for s in a.seeds:
        for arm in ARMS:
            cfg = cfgs[(s, arm)]
            d = Path(cfg.out_dir) / cfg.name
            if pilot.run_is_complete(d, cfg):
                print(f"skip (complete): {cfg.name}", flush=True)
            else:
                print(f"run: {cfg.name}", flush=True)
                run(cfg, base_factory)
                if not pilot.run_is_complete(d, cfg):
                    raise SystemExit(f"refusing to choose: {cfg.name} did not finish")
            worst[arm].append(_worst(d, cfg))
            wall[cfg.name] = _wall(d)

    print(f"{'arm':>22} {'seed':>5} {'worst-device loss':>18}")
    for arm in ARMS:
        for s, v in zip(a.seeds, worst[arm]):
            print(f"{arm:>22} {s:>5} {v:>18.4f}")
    for name, w in wall.items():
        if w is not None:
            print(f"wall time {name}: {w:.0f} s")
    if sorted(a.seeds) != sorted(DEV_SEEDS):
        print(f"no choice: the selection rule needs both dev seeds {list(DEV_SEEDS)}; "
              "summary.json not written")
        return {"seeds": list(a.seeds), "worst": worst, "choice": None, "wall_seconds": wall}
    choice = choose(worst)
    print(f"B lower than A on {choice['b_lower_on']} of {len(a.seeds)} seeds")
    print(f"chosen: {choice['chosen']}")
    if choice["worse_than_uniform_on_both"]:
        print("WARNING: the chosen arm is worse than uniform on both seeds; it still goes forward as "
              "declared. Tell the team before any main seed is run.")

    summary = {"seeds": list(a.seeds), "worst": worst, "choice": choice,
               "settings": {k: v for k, v in pilot.cfg_dict(next(iter(cfgs.values()))).items()
                            if k not in ("name", "seed", "arm")},
               "measure": "worst-device test loss over all devices, mean of the last 3 rounds",
               "rule": "B (superquantile_referee) only if strictly lower than A (superquantile) on "
                       "every seed; otherwise A",
               "wall_seconds": wall}
    path = out_dir / "bakeoff" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2))
    print(f"wrote {path}")
    return summary


if __name__ == "__main__":
    main()
