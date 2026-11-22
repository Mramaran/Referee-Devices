"""Pilot: 5 seeds x 3 arms on the 8-node config, then the pre-registered gate.

``python scripts/pilot.py`` runs the 15 runs (skipping complete ones) and prints the verdict.
``--seeds 100,101 --arms referee`` runs a subset (copy run directories together afterwards);
``--summarize-only`` only reads existing runs. The win rule (worst-device test loss, mean of
the last 3 rounds, strict <) and the gate (>= 4 of 5 wins against both baselines) are fixed.
score_batch (and every other setting) comes from the RunConfig defaults as fixed at the freeze
commit; the resolved frozen config is printed before any run. Each run dir gets provenance.json.
Refusals (bad seeds, freeze/diff guard, config mismatch, invalid runs) exit non-zero; a valid
FAIL verdict exits 0. --out-dir is resolved against the repo root.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import json
import math
import platform
import shutil
import socket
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
GUARDED_PATHS = ("referee", "scripts", "pyproject.toml", "requirements.lock.txt")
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


def cfg_dict(cfg) -> dict:
    """Config as plain JSON data without ``out_dir`` (where it ran is not part of the setting)."""
    d = json.loads(json.dumps(dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else dict(cfg)))
    d.pop("out_dir", None)
    return d


def diff_keys(a: dict, b: dict) -> list[str]:
    return sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))


def resolve_out_dir(out_dir) -> Path:
    p = Path(out_dir)
    return p if p.is_absolute() else ROOT / p


# --- safety guards (pure decision functions take git output, so tests need no git) ----------

def check_not_shallow(output: str) -> None:
    if output.strip() == "true":
        raise SystemExit("refusing to run: this is a shallow clone, so the freeze commit may be missing "
                         "from history. Run: git fetch --unshallow")


def find_freeze_sha(log_lines) -> str:
    """``log_lines``: ``'<sha> <subject>'`` per commit. Exactly one freeze commit must exist."""
    shas = [l.split(" ", 1)[0] for l in log_lines if l.split(" ", 1)[1:] == [FREEZE_SUBJECT]]
    if not shas:
        raise SystemExit(f"refusing to run: no commit with subject '{FREEZE_SUBJECT}' in the git history")
    if len(shas) > 1:
        raise SystemExit(f"refusing to run: {len(shas)} commits have subject '{FREEZE_SUBJECT}'; "
                         "there must be exactly one")
    return shas[0]


def check_clean_tree(porcelain: str) -> None:
    if porcelain.strip():
        raise SystemExit("refusing to run: uncommitted changes in " + ", ".join(GUARDED_PATHS)
                         + ":\n" + porcelain)


def check_no_post_freeze_changes(changed_names: str) -> None:
    if changed_names.strip():
        raise SystemExit("refusing to run: these files changed between the freeze commit and HEAD "
                         "(no code or config change is allowed after the freeze):\n" + changed_names)


def check_existing_run(run_dir, cfg: RunConfig) -> None:
    p = Path(run_dir) / "config.json"
    if not p.exists():
        return
    old = {k: v for k, v in json.loads(p.read_text()).items() if k != "out_dir"}
    keys = diff_keys(old, cfg_dict(cfg))
    if keys:
        raise SystemExit(f"refusing to run: {p} differs from the frozen config in {keys}. A pilot seed is "
                         "run exactly once with the frozen settings; never rerun with changed settings.")


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        err = getattr(e, "stderr", None) or str(e)
        raise SystemExit(f"git {' '.join(args)} failed: {err.strip()}\nRun this inside a git clone of the "
                         f"repository; if git reports 'dubious ownership', run: "
                         f"git config --global --add safe.directory {ROOT}")


def git_guards() -> dict:
    check_not_shallow(_git("rev-parse", "--is-shallow-repository"))
    freeze = find_freeze_sha(_git("log", "--format=%H %s").splitlines())
    dirty = _git("status", "--porcelain", "--", *GUARDED_PATHS)
    check_clean_tree(dirty)
    check_no_post_freeze_changes(_git("diff", "--name-only", freeze, "HEAD", "--", *GUARDED_PATHS))
    return {"head": _git("rev-parse", "HEAD").strip(), "freeze_sha": freeze, "dirty": dirty}


NO_GIT = {"head": None, "freeze_sha": None, "dirty": ""}


def _version(pkg):
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_provenance(git_info: dict) -> dict:
    gpu = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001 - provenance must never stop a run
        pass
    return {"head": git_info["head"], "freeze_sha": git_info["freeze_sha"], "dirty": git_info["dirty"],
            "hostname": socket.gethostname(), "python": platform.python_version(),
            "torch": _version("torch"), "transformers": _version("transformers"),
            "peft": _version("peft"), "bitsandbytes": _version("bitsandbytes"), "gpu": gpu}


# --- running -------------------------------------------------------------------------------

def _run(cfg, base_factory):
    from referee.engine import run

    return run(cfg, base_factory)


def print_frozen_config(cfg: RunConfig) -> None:
    print("frozen config: " + ", ".join(f"{k}={getattr(cfg, k)}" for k in
          ("score_batch", "infer_quant", "rounds", "lr", "n_trainers", "n_infer_only",
           "se_cut", "lam", "tail_frac")))


def _prepare_dir(d: Path, cfg: RunConfig) -> None:
    """Reset an incomplete run of this exact config; refuse a directory we cannot vouch for."""
    if not d.exists():
        return
    if not (d / "config.json").exists():
        if {x.name for x in d.iterdir()} <= {"provenance.json"}:
            return
        raise SystemExit(f"refusing to run: {d} exists without config.json (a copy in progress?). "
                         "Inspect or remove it yourself.")
    check_existing_run(d, cfg)
    print(f"note: {cfg.name} is incomplete; rerunning from scratch")
    shutil.rmtree(d)


def run_pilot(seeds, arms, out_dir="runs", base_factory=None, git_checks=True, summarize_only=False):
    check_seeds(seeds)
    for a in arms:
        if a not in ARMS:
            raise ValueError(f"unknown arm {a}")
    out_dir = str(resolve_out_dir(out_dir))
    print(f"out dir: {out_dir}")
    info = git_guards() if git_checks else dict(NO_GIT)
    if not summarize_only:
        print_frozen_config(pilot_config(seeds[0], arms[0], out_dir))
        for s in seeds:
            for a in arms:
                cfg = pilot_config(s, a, out_dir)
                d = run_dir_of(cfg)
                check_existing_run(d, cfg)
                if run_is_complete(d, cfg):
                    print(f"skip (complete): {cfg.name}")
                    continue
                _prepare_dir(d, cfg)
                d.mkdir(parents=True, exist_ok=True)
                (d / "provenance.json").write_text(json.dumps(collect_provenance(info), indent=2))
                print(f"run: {cfg.name}")
                _run(cfg, base_factory)
    return summarize(out_dir, info if git_checks else None)


def missing_runs(seeds, arms, out_dir):
    out = []
    for s in seeds:
        for a in arms:
            cfg = pilot_config(s, a, out_dir)
            if not run_is_complete(run_dir_of(cfg), cfg):
                out.append((s, a))
    return out


def validate_runs(out_dir, git_info=None):
    """``(problems, provenance per run)``; no problems means the 15 runs are sound."""
    problems, provs = [], {}
    for s in PILOT_SEEDS:
        for a in ARMS:
            cfg = pilot_config(s, a, out_dir)
            d, tag = run_dir_of(cfg), f"{a}_s{s}"
            cp = d / "config.json"
            if not cp.exists():
                problems.append(f"{tag}: config.json missing")
            else:
                got = {k: v for k, v in json.loads(cp.read_text()).items() if k != "out_dir"}
                keys = diff_keys(got, cfg_dict(cfg))
                if keys:
                    problems.append(f"{tag}: config differs from the frozen pilot config in {keys}")
            try:
                rows = _read_metrics(d)
            except (OSError, ValueError):
                rows = []
            if len(rows) != cfg.rounds + 1:
                problems.append(f"{tag}: {len(rows)} metric rows, expected {cfg.rounds + 1}")
            for i, row in enumerate(rows):
                tl = row.get("test_loss")
                if row.get("round") != i:
                    problems.append(f"{tag}: row {i} has round={row.get('round')}")
                    break
                if not isinstance(tl, list) or len(tl) != cfg.n_devices:
                    problems.append(f"{tag}: row {i} has {len(tl) if isinstance(tl, list) else tl} "
                                    f"test_loss entries, expected {cfg.n_devices}")
                    break
                if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in tl):
                    problems.append(f"{tag}: row {i} has a non-finite test_loss")
                    break
            pp = d / "provenance.json"
            if not pp.exists():
                problems.append(f"{tag}: provenance.json missing")
                continue
            provs[(s, a)] = json.loads(pp.read_text())
    freezes = {p.get("freeze_sha") for p in provs.values()}
    if len(freezes) > 1:
        problems.append(f"provenance freeze_sha differs across runs: {sorted(map(str, freezes))}")
    if git_info is not None:
        for k, p in provs.items():
            if p.get("freeze_sha") != git_info["freeze_sha"]:
                problems.append(f"{k[1]}_s{k[0]}: provenance freeze_sha {p.get('freeze_sha')} != repo "
                                f"freeze commit {git_info['freeze_sha']}")
    for k, p in provs.items():
        if p.get("dirty"):
            problems.append(f"{k[1]}_s{k[0]}: run started with a dirty tree: {p['dirty']!r}")
    return problems, provs


def summarize(out_dir="runs", git_info=None):
    miss = missing_runs(PILOT_SEEDS, ARMS, out_dir)
    if miss:
        print("missing or incomplete runs: " + ", ".join(f"{a}_s{s}" for s, a in miss))
        return None
    problems, provs = validate_runs(out_dir, git_info)
    if problems:
        print("REFUSING TO SUMMARIZE; problems found:")
        for p in problems:
            print("  - " + p)
        raise SystemExit(1)
    worst = {a: [worst_loss_of(run_dir_of(pilot_config(s, a, out_dir))) for s in PILOT_SEEDS] for a in ARMS}
    g = gate(worst)
    frozen = {k: v for k, v in cfg_dict(pilot_config(PILOT_SEEDS[0], "referee", out_dir)).items()
              if k not in ("name", "seed", "arm")}
    provenance = {f"{a}_s{s}": provs[(s, a)] for s in PILOT_SEEDS for a in ARMS}
    head = git_info["head"] if git_info else None
    summary = {"seeds": PILOT_SEEDS, "worst_loss": worst, "gate": g, "head": head,
               "frozen_config": frozen, "provenance": provenance}
    path = Path(out_dir) / "pilot" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, allow_nan=False))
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
        g = run_pilot(a.seeds, a.arms, a.out_dir, summarize_only=a.summarize_only)
    except ValueError as e:
        raise SystemExit(str(e))
    if a.summarize_only and g is None:
        raise SystemExit(1)
    return g


if __name__ == "__main__":
    main()
