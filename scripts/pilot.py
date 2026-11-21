"""Pilot: 5 seeds x 3 arms on the 8-node config, then the pre-registered gate.

``python scripts/pilot.py`` runs the 15 runs (skipping complete ones) and prints the verdict.
``--seeds 100,101 --arms referee`` runs a subset (copy run directories together afterwards);
``--summarize-only`` only reads existing runs. The win rule (worst-device test loss, mean of
the last 3 rounds, strict <) and the gate (>= 4 of 5 wins against both baselines) are fixed.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from referee.config import RunConfig  # noqa: E402
from referee.metrics import paired_wins, worst_device_loss  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PILOT_SEEDS = [100, 101, 102, 103, 104]
ARMS = ["referee", "uniform", "referee_trainers_only"]
FREEZE_SUBJECT = "chore: freeze config and win rule before pilot"


def check_seeds(seeds) -> None:
    bad = [s for s in seeds if s not in PILOT_SEEDS]
    if bad:
        raise ValueError(f"seeds {bad} are not pilot seeds {PILOT_SEEDS}")


def gate(results: dict) -> dict:
    ref = np.array(results["referee"], dtype=float)
    wu = paired_wins(ref, np.array(results["uniform"], dtype=float))
    wt = paired_wins(ref, np.array(results["referee_trainers_only"], dtype=float))
    return {"wins_vs_uniform": int(wu), "wins_vs_trainers_only": int(wt),
            "pass": bool(wu >= 4 and wt >= 4)}


def pilot_config(seed: int, arm: str, out_dir: str = "runs") -> RunConfig:
    return RunConfig(name=f"pilot/{arm}_s{seed}", seed=seed, arm=arm,
                     n_trainers=4, n_infer_only=4, out_dir=out_dir)


def _read_metrics(run_dir):
    return [json.loads(l) for l in (Path(run_dir) / "metrics.jsonl").read_text().splitlines() if l.strip()]


def run_is_complete(run_dir, cfg: RunConfig) -> bool:
    try:
        return len(_read_metrics(run_dir)) == cfg.rounds + 1
    except (OSError, ValueError):
        return False


def worst_loss_of(run_dir) -> float:
    return worst_device_loss(np.array([m["test_loss"] for m in _read_metrics(run_dir)]), 3)


def run_dir_of(cfg: RunConfig) -> Path:
    return Path(cfg.out_dir) / cfg.name


# --- safety guards -------------------------------------------------------------------------

def check_freeze_commit(subjects) -> None:
    if FREEZE_SUBJECT not in list(subjects):
        raise SystemExit(f"refusing to run: commit '{FREEZE_SUBJECT}' is not in the git history")


def check_clean_tree(porcelain: str) -> None:
    if porcelain.strip():
        raise SystemExit("refusing to run: uncommitted changes in referee/, scripts/ or pyproject.toml "
                         "after the freeze commit:\n" + porcelain)


def check_existing_run(run_dir, cfg: RunConfig) -> None:
    p = Path(run_dir) / "config.json"
    if not p.exists():
        return
    if json.loads(p.read_text()) != json.loads(json.dumps(dataclasses.asdict(cfg))):
        raise SystemExit(f"refusing to run: {p} differs from the frozen config. A pilot seed is run "
                         "exactly once with the frozen settings; never rerun with changed settings.")


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def git_guards() -> None:
    check_freeze_commit(_git("log", "--format=%s").splitlines())
    check_clean_tree(_git("status", "--porcelain", "--", "referee", "scripts", "pyproject.toml"))


# --- running -------------------------------------------------------------------------------

def _run(cfg, base_factory):
    from referee.engine import run

    return run(cfg, base_factory)


def missing_runs(seeds, arms, out_dir):
    return [(s, a) for s in seeds for a in arms
            if not run_is_complete(run_dir_of(pilot_config(s, a, out_dir)), pilot_config(s, a, out_dir))]


def run_pilot(seeds, arms, out_dir="runs", base_factory=None, git_checks=True, summarize_only=False):
    check_seeds(seeds)
    for a in arms:
        if a not in ARMS:
            raise ValueError(f"unknown arm {a}")
    if git_checks and not summarize_only:
        git_guards()
    if not summarize_only:
        for s in seeds:
            for a in arms:
                cfg = pilot_config(s, a, out_dir)
                d = run_dir_of(cfg)
                check_existing_run(d, cfg)
                if run_is_complete(d, cfg):
                    print(f"skip (complete): {cfg.name}")
                    continue
                if d.exists():
                    print(f"note: {cfg.name} is incomplete; rerunning from scratch")
                    shutil.rmtree(d)
                print(f"run: {cfg.name}")
                _run(cfg, base_factory)
    return summarize(out_dir, git_checks)


def summarize(out_dir="runs", git_checks=True):
    miss = missing_runs(PILOT_SEEDS, ARMS, out_dir)
    if miss:
        print("missing or incomplete runs: " + ", ".join(f"{a}_s{s}" for s, a in miss))
        return None
    worst = {a: [worst_loss_of(run_dir_of(pilot_config(s, a, out_dir))) for s in PILOT_SEEDS] for a in ARMS}
    g = gate(worst)
    cfg_json = json.loads((run_dir_of(pilot_config(PILOT_SEEDS[0], "referee", out_dir)) / "config.json").read_text())
    frozen = {k: v for k, v in cfg_json.items() if k not in ("name", "seed", "arm")}
    try:
        head = _git("rev-parse", "HEAD").strip() if git_checks else None
    except (OSError, subprocess.CalledProcessError):
        head = None
    summary = {"seeds": PILOT_SEEDS, "worst_loss": worst, "gate": g, "head": head, "frozen_config": frozen}
    path = Path(out_dir) / "pilot" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2))
    print(f"{'seed':>5} {'referee':>10} {'uniform':>10} {'trainers-only':>14} {'win vs unif':>12} {'win vs t-only':>14}")
    for i, s in enumerate(PILOT_SEEDS):
        r, u, t = worst["referee"][i], worst["uniform"][i], worst["referee_trainers_only"][i]
        print(f"{s:>5} {r:>10.4f} {u:>10.4f} {t:>14.4f} {str(r < u):>12} {str(r < t):>14}")
    print(f"wins vs uniform: {g['wins_vs_uniform']}/5, vs trainers-only: {g['wins_vs_trainers_only']}/5")
    print("GATE: PASS" if g["pass"] else "GATE: FAIL")
    return g


def _csv(s):
    return [x.strip() for x in s.split(",") if x.strip()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=lambda s: [int(x) for x in _csv(s)], default=PILOT_SEEDS)
    p.add_argument("--arms", type=_csv, default=ARMS)
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--summarize-only", action="store_true")
    a = p.parse_args(argv)
    try:
        return run_pilot(a.seeds, a.arms, a.out_dir, summarize_only=a.summarize_only)
    except ValueError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
