"""Main experiment: main seeds 0-9 x 5 arms on the 8-node config, then the summary.

``python scripts/main_experiment.py --seeds 0,1,2,3,4`` runs every arm of those seeds
(skipping complete runs; an interrupted run restarts from round 0). Split the work by seed
across machines, never the arms of one seed. Then copy every ``runs/main/<arm>_s<seed>/``
directory onto one machine and run ``--summarize-only``.

Arms and measures are fixed before any main seed is run (docs/midway/notes.md, "Main
experiment: declared before any run"): the chosen fallback ``superquantile_referee`` (B)
against ``uniform``, ``fedavg``, ``referee_trainers_only`` and ``superquantile`` (A).
Measure: worst-device test loss over all 8 devices, mean of the last 3 rounds; paired by
seed, a win is strictly lower. Accuracy: mean over devices of test accuracy, mean of the last
3 rounds; B's gap to fedavg in points. Settings are the pilot's frozen config, set
explicitly here. Every run records provenance.json (git commit, GPU, library versions); the
summary refuses runs from different commits, from a dirty tree, or with arms of one seed on
different data or (unless --allow-mixed-hardware) different hardware.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from referee import seeds  # noqa: E402
from referee.config import RunConfig  # noqa: E402
from referee.metrics import bootstrap_ci, paired_wins  # noqa: E402


def _load_pilot():
    spec = importlib.util.spec_from_file_location("_pilot_for_main", Path(__file__).resolve().parent / "pilot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pilot = _load_pilot()

B = "superquantile_referee"
ARMS = (B, "uniform", "fedavg", "referee_trainers_only", "superquantile")
SEEDS = tuple(sorted(seeds.MAIN))
# the pilot's frozen config; everything else is the RunConfig default
SETTINGS = dict(n_trainers=4, n_infer_only=4, rounds=30, lr=1e-4, score_batch=256, infer_quant="4bit")
GUARDED_PATHS = ("referee", ":(exclude)referee/flower_app", "scripts/main_experiment.py",
                 "scripts/pilot.py", "pyproject.toml", "requirements.lock.txt")
CLAIM_NOTE = ("The Round 1 claim (worst-device loss lower in >= 9 of 10 paired seeds) is reported as "
              "not met: the pilot gate failed and the pre-declared fallback is in use.")


def main_config(seed: int, arm: str, out_dir) -> RunConfig:
    return RunConfig(name=f"main/{arm}_s{seed}", seed=seed, arm=arm, out_dir=str(out_dir), **SETTINGS)


def check_clean_tree(porcelain: str) -> None:
    if porcelain.strip():
        raise SystemExit("refusing to run: uncommitted changes in the code that sets the results "
                         "(commit or discard them first):\n" + porcelain)


def git_info() -> dict:
    dirty = pilot._git("status", "--porcelain", "--", *GUARDED_PATHS)
    check_clean_tree(dirty)
    return {"head": pilot._git("rev-parse", "HEAD").strip(), "dirty": dirty}


def _check_existing(d: Path, cfg: RunConfig) -> None:
    cp = d / "config.json"
    if cp.exists():
        old = {k: v for k, v in pilot.read_json(cp, f"run {cfg.name} config.json").items() if k != "out_dir"}
        keys = pilot.diff_keys(old, pilot.cfg_dict(cfg))
        if keys:
            raise SystemExit(f"refusing: {cp} differs from the main-experiment config in {keys}. "
                             "Never rerun a main seed with changed settings.")


def mean_acc_of(run_dir, last_k: int = 3) -> float:
    rows = pilot._read_metrics(run_dir)
    return float(np.mean([np.mean(r["test_acc"]) for r in rows[-last_k:]]))


def run_seeds(seed_list, out_dir, base_factory=None, git_checks=True) -> None:
    info = git_info() if git_checks else {"head": None, "dirty": ""}
    print("settings: " + ", ".join(f"{k}={v}" for k, v in SETTINGS.items())
          + "; lam=1.0, tail_frac=0.25, se_cut=1.0")
    print(f"commit: {info['head']}")
    cfgs = [main_config(s, a, out_dir) for s in seed_list for a in ARMS]
    for cfg in cfgs:              # refuse changed settings before spending any GPU time
        _check_existing(Path(cfg.out_dir) / cfg.name, cfg)
    from referee.engine import run

    for cfg in cfgs:
        d = Path(cfg.out_dir) / cfg.name
        if pilot.run_is_complete(d, cfg):
            print(f"skip (complete): {cfg.name}", flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)
        (d / "provenance.json").write_text(json.dumps(
            pilot.collect_provenance({**info, "freeze_sha": info["head"]}), indent=2))
        print(f"run: {cfg.name}", flush=True)
        t0 = time.perf_counter()
        run(cfg, base_factory)
        print(f"done: {cfg.name} in {time.perf_counter() - t0:.0f} s", flush=True)


def _validate(out_dir, allow_mixed_hardware: bool) -> tuple[list[str], dict, list[str]]:
    problems, provs, datas = [], {}, {}
    for s in SEEDS:
        for a in ARMS:
            cfg = main_config(s, a, out_dir)
            d, tag = Path(cfg.out_dir) / cfg.name, f"{a}_s{s}"
            cp = d / "config.json"
            if not cp.exists():
                problems.append(f"{tag}: config.json missing")
            else:
                got = {k: v for k, v in json.loads(cp.read_text()).items() if k != "out_dir"}
                keys = pilot.diff_keys(got, pilot.cfg_dict(cfg))
                if keys:
                    problems.append(f"{tag}: config differs from the main-experiment config in {keys}")
            for row in pilot._read_metrics(d):
                tl = row.get("test_loss")
                if not isinstance(tl, list) or len(tl) != cfg.n_devices or \
                        not all(isinstance(x, (int, float)) and math.isfinite(x) for x in tl):
                    problems.append(f"{tag}: round {row.get('round')} has missing or non-finite test_loss")
                    break
            for name, store in (("data.json", datas), ("provenance.json", provs)):
                p = d / name
                if not p.exists():
                    problems.append(f"{tag}: {name} missing")
                else:
                    store[(s, a)] = json.loads(p.read_text())
    heads = {p.get("head") for p in provs.values()}
    if len(heads) > 1:
        problems.append(f"runs come from different commits: {sorted(map(str, heads))}; every machine "
                        "must run the same commit")
    for (s, a), p in provs.items():
        if p.get("dirty"):
            problems.append(f"{a}_s{s}: run started with a dirty tree: {p['dirty']!r}")
    problems += pilot.consistency_problems(datas, pilot.DATA_KEYS)
    mixed = pilot.consistency_problems(provs, pilot.HARDWARE_KEYS)
    if not allow_mixed_hardware:
        problems += [m + " (all arms of a seed must run on one machine)" for m in mixed]
        mixed = []
    return problems, provs, mixed


def summarize(out_dir, allow_mixed_hardware: bool = False):
    out_dir = Path(out_dir)
    missing = [f"{a}_s{s}" for s in SEEDS for a in ARMS
               if not pilot.run_is_complete(out_dir / "main" / f"{a}_s{s}", main_config(s, a, out_dir))]
    if missing:
        print(f"missing or incomplete runs ({len(missing)}): " + ", ".join(missing))
        return None
    problems, provs, mixed = _validate(out_dir, allow_mixed_hardware)
    if problems:
        print("REFUSING TO SUMMARIZE; problems found:")
        for p in problems:
            print("  - " + p)
        raise SystemExit(1)
    dirs = {(s, a): out_dir / "main" / f"{a}_s{s}" for s in SEEDS for a in ARMS}
    worst = {a: [pilot.worst_loss_of(dirs[(s, a)]) for s in SEEDS] for a in ARMS}
    acc = {a: [mean_acc_of(dirs[(s, a)]) for s in SEEDS] for a in ARMS}
    others = [a for a in ARMS if a != B]
    wins = {a: paired_wins(worst[B], worst[a]) for a in others}
    diff = {a: np.asarray(worst[a]) - np.asarray(worst[B]) for a in others}
    ci = {a: bootstrap_ci(diff[a]) for a in others}
    gap = 100 * (float(np.mean(acc[B])) - float(np.mean(acc["fedavg"])))

    print(f"{'seed':>5} " + " ".join(f"{a:>22}" for a in ARMS))
    for i, s in enumerate(SEEDS):
        print(f"{s:>5} " + " ".join(f"{worst[a][i]:>22.4f}" for a in ARMS))
    print(f"{'mean':>5} " + " ".join(f"{np.mean(worst[a]):>22.4f}" for a in ARMS))
    for a in others:
        print(f"B lower than {a} on {wins[a]} of {len(SEEDS)} seeds; mean reduction "
              f"{diff[a].mean():+.4f} (95% bootstrap CI {ci[a][0]:+.4f} to {ci[a][1]:+.4f})")
    print("mean accuracy, last 3 rounds: " + ", ".join(f"{a} {100 * np.mean(acc[a]):.2f}%" for a in ARMS))
    print(f"accuracy gap B - fedavg: {gap:+.2f} points")
    print(CLAIM_NOTE)
    for m in mixed:
        print("WARNING (allowed by --allow-mixed-hardware): " + m)

    summary = {"seeds": list(SEEDS), "arms": list(ARMS), "worst": worst, "accuracy": acc, "wins": wins,
               "mean_reduction": {a: float(diff[a].mean()) for a in others},
               "bootstrap_ci_95": {a: list(ci[a]) for a in others},
               "accuracy_gap_vs_fedavg_points": gap, "claim_note": CLAIM_NOTE,
               "head": next(iter(provs.values())).get("head"),
               "settings": {k: v for k, v in pilot.cfg_dict(main_config(0, B, out_dir)).items()
                            if k not in ("name", "seed", "arm")},
               "provenance": {f"{a}_s{s}": p for (s, a), p in provs.items()}, "mixed_hardware": mixed}
    path = out_dir / "main" / "summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f"wrote {path}")
    return summary


def _csv_ints(s):
    return [int(x) for x in s.split(",") if x.strip()]


def main(argv=None, base_factory=None, git_checks=True):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=_csv_ints, default=list(SEEDS),
                   help="comma-separated main seeds to run on this machine, e.g. 0,1,2,3,4")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--summarize-only", action="store_true",
                   help="do not run; summarise all 50 runs found under <out-dir>/main")
    p.add_argument("--allow-mixed-hardware", action="store_true",
                   help="accept arms of one seed run on different GPUs or library versions")
    a = p.parse_args(argv)
    out_dir = pilot.resolve_out_dir(a.out_dir)
    print(f"out dir: {out_dir}")
    if a.summarize_only:
        out = summarize(out_dir, a.allow_mixed_hardware)
        if out is None:
            raise SystemExit(1)
        return out
    if not a.seeds:
        raise SystemExit("refusing: no seeds given")
    bad = [s for s in a.seeds if s not in SEEDS]
    if bad:
        raise SystemExit(f"refusing seeds {bad}: the main experiment uses main seeds 0-9 only")
    if len(set(a.seeds)) != len(a.seeds):
        raise SystemExit(f"refusing seeds {a.seeds}: a seed is listed twice")
    run_seeds(a.seeds, out_dir, base_factory, git_checks)
    print("this machine's seeds are done; copy runs/main/<arm>_s<seed>/ to one machine and run "
          "--summarize-only once all 50 runs are there")
    return None


if __name__ == "__main__":
    main()
