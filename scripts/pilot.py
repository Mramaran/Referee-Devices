"""Pilot: 5 seeds x 3 arms on the 8-node config, then the pre-registered gate.

``python scripts/pilot.py`` runs the 15 runs (skipping complete ones) and prints the verdict.
To spread the work over machines, split by seed and run all three arms of a seed on one
machine (``--seeds 100,101`` here, ``--seeds 102,103,104`` there), then copy the run
directories together and run ``--summarize-only``. The win rule (worst-device test loss,
mean of the last 3 rounds, strict <) and the gate (>= 4 of 5 wins against both baselines)
are fixed. score_batch (and every other setting) comes from the RunConfig defaults as fixed
at the freeze commit (score_batch = max(stall-check value, agreement-check minimum)); the
resolved frozen config is printed before any run, and a frozen score_batch/infer_quant that
contradicts a recorded agreement-check decision (docs/midway/agreement_sb*.json) is refused.
Each run dir gets provenance.json (plus the engine's data.json and run_summary.json).
The freeze guard covers what can change pilot results: referee/ (except referee/flower_app/),
scripts/pilot.py, pyproject.toml and requirements.lock.txt; Flower demo notes go to
docs/midway/notes.md. Summarizing refuses when the three arms of a seed differ in data
(split hashes, token fingerprints, dataset) or, unless --allow-mixed-hardware (recorded in
summary.json), in GPU or library versions. Refusals (bad seeds, freeze/diff guard, config
mismatch, invalid runs) exit non-zero; a valid FAIL verdict exits 0. --out-dir is resolved
against the repo root.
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
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from referee import seeds  # noqa: E402
from referee.config import RunConfig  # noqa: E402
from referee.metrics import paired_wins, worst_device_loss  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PILOT_SEEDS = list(seeds.PILOT)
ARMS = ["referee", "uniform", "referee_trainers_only"]
# git pathspecs of everything that can change pilot results (Flower app and notes excluded)
GUARDED_PATHS = ("referee", ":(exclude)referee/flower_app", "scripts/pilot.py", "pyproject.toml",
                 "requirements.lock.txt")
FREEZE_SUBJECT = "chore: freeze config and win rule before pilot"
AGREEMENT_DIR = ROOT / "docs" / "midway"
# must agree across the three arms of a seed: always (data) / unless --allow-mixed-hardware
DATA_KEYS = ("split_hashes", "token_fingerprints", "dataset")
HARDWARE_KEYS = ("gpu", "torch", "transformers", "peft", "bitsandbytes", "scipy")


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


def read_json(path, what: str):
    """JSON file contents; a corrupt file stops with a message naming the run and file."""
    try:
        return json.loads(Path(path).read_text())
    except json.JSONDecodeError as e:
        raise SystemExit(f"refusing to run: {what}: {path} is not valid JSON ({e})")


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
    d = json.loads(json.dumps(cfg.as_dict() if hasattr(cfg, "as_dict") else dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else dict(cfg)))
    d.pop("out_dir", None)
    return d


# keys that older config.json files lack, compared as their default when absent
ABSENT_DEFAULTS = {"mu": 0.0, "drop": ""}


def diff_keys(a: dict, b: dict) -> list[str]:
    return sorted(k for k in set(a) | set(b)
                  if a.get(k, ABSENT_DEFAULTS.get(k, "<absent>")) != b.get(k, ABSENT_DEFAULTS.get(k, "<absent>")))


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


def guarded_desc() -> str:
    return "referee/ (except referee/flower_app/), scripts/pilot.py, pyproject.toml, requirements.lock.txt"


def check_clean_tree(porcelain: str) -> None:
    if porcelain.strip():
        raise SystemExit("refusing to run: uncommitted changes in " + guarded_desc() + ":\n" + porcelain)


def check_no_post_freeze_changes(changed_names: str) -> None:
    if changed_names.strip():
        raise SystemExit("refusing to run: these files changed between the freeze commit and HEAD "
                         "(no code or config change is allowed after the freeze):\n" + changed_names)


def check_existing_run(run_dir, cfg: RunConfig) -> None:
    p = Path(run_dir) / "config.json"
    if not p.exists():
        return
    old = {k: v for k, v in read_json(p, f"run {cfg.name} config.json").items() if k != "out_dir"}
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
            **{pkg: _version(pkg) for pkg in ("torch", "transformers", "peft", "bitsandbytes",
                                               "scipy", "numpy", "datasets", "flwr")},
            "gpu": gpu}


# --- agreement-check decision (scripts/agreement_check.py writes agreement_sb<N>.json) ------

def agreement_records(directory=None) -> list[dict]:
    """``[{"file", "score_batch", "passed", "action"}]`` from ``agreement_sb*.json``."""
    d = Path(directory) if directory is not None else AGREEMENT_DIR
    out = []
    for f in sorted(d.glob("agreement_sb*.json")) if d.is_dir() else []:
        data = read_json(f, "agreement-check record")
        dec = data.get("decision", {})
        out.append({"file": f.name, "score_batch": int(data.get("score_batch", dec.get("score_batch", 0))),
                    "passed": bool(dec.get("passed")), "action": dec.get("action")})
    return out


def agreement_minimum(records) -> int | None:
    """Smallest score_batch at which 4-bit passed the agreement check, or None."""
    passing = [r["score_batch"] for r in records if r["passed"]]
    return min(passing) if passing else None


def agreement_governing(records, score_batch: int) -> dict | None:
    """The record that governs a 4-bit run at ``score_batch``: the one with the largest
    score_batch <= it (a check at a larger batch says nothing about a smaller one, and a
    failure at a larger batch overrides a pass at a smaller one). None if there is none."""
    below = [r for r in records if r["score_batch"] <= score_batch]
    return max(below, key=lambda r: r["score_batch"]) if below else None


def check_agreement(cfg: RunConfig, records) -> None:
    """Refuse a frozen 4-bit config the recorded agreement-check decision rejects.

    Rule (4bit only; 8bit/fp32 are never refused): if records exist and none passed,
    refuse with the 8bit advice; otherwise the record with the largest score_batch <=
    cfg.score_batch must exist and have passed. No records: print a note and run."""
    if cfg.infer_quant != "4bit":
        return
    if not records:
        print("note: no agreement-check decision recorded in docs/midway/agreement_sb*.json; "
              "4bit is not validated against 8bit for this freeze")
        return
    tried = ", ".join(f"{r['file']}: {r['action']}" for r in records)
    n = agreement_minimum(records)
    if n is None:
        raise SystemExit("refusing to run: the agreement check never passed with 4bit (" + tried
                         + "), but the frozen config has infer_quant='4bit'; set "
                         "infer_quant='8bit' in referee/config.py")
    gov = agreement_governing(records, cfg.score_batch)
    if gov is None:
        raise SystemExit(f"refusing to run: no agreement-check record at score_batch <= "
                         f"{cfg.score_batch} ({tried}); the agreement check validated 4bit only at "
                         f"score_batch >= {n}; freeze score_batch = max(stall-check value, "
                         "agreement-check minimum)")
    if not gov["passed"]:
        above = sorted(r["score_batch"] for r in records
                       if r["passed"] and r["score_batch"] > cfg.score_batch)
        hint = (f"; it passed at score_batch >= {above[0]}, so freeze a score_batch there"
                if above else "; set infer_quant='8bit' in referee/config.py or freeze a "
                "score_batch whose governing record passed")
        raise SystemExit(f"refusing to run: the agreement check failed at score_batch="
                         f"{gov['score_batch']} ({gov['file']}: {gov['action']}), the largest "
                         f"recorded batch <= the frozen score_batch={cfg.score_batch}" + hint
                         + f" (records: {tried})")


# --- running -------------------------------------------------------------------------------

def _run(cfg, base_factory):
    from referee.engine import run

    return run(cfg, base_factory)


def print_frozen_config(cfg: RunConfig, records=()) -> None:
    print("frozen config: " + ", ".join(f"{k}={getattr(cfg, k)}" for k in
          ("score_batch", "infer_quant", "rounds", "lr", "n_trainers", "n_infer_only",
           "se_cut", "lam", "tail_frac")))
    n = agreement_minimum(records)
    if n is not None:
        agree = f"agreement-check minimum for 4bit: {n}"
    elif records:
        agree = "agreement check never passed for 4bit: set infer_quant='8bit'"
    else:
        agree = "agreement-check minimum: none recorded in docs/midway/agreement_sb*.json"
    print("score_batch must equal max(stall-check value, agreement-check minimum); " + agree)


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


def run_pilot(seeds, arms, out_dir="runs", base_factory=None, git_checks=True, summarize_only=False,
              allow_mixed_hardware=False, agreement_dir=None):
    check_seeds(seeds)
    for a in arms:
        if a not in ARMS:
            raise ValueError(f"unknown arm {a}")
    out_dir = str(resolve_out_dir(out_dir))
    print(f"out dir: {out_dir}")
    info = git_guards() if git_checks else dict(NO_GIT)
    records = agreement_records(agreement_dir)
    check_agreement(pilot_config(seeds[0], arms[0], out_dir), records)
    if not summarize_only:
        print_frozen_config(pilot_config(seeds[0], arms[0], out_dir), records)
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
                t0 = time.perf_counter()
                _run(cfg, base_factory)
                print(f"done: {cfg.name} in {time.perf_counter() - t0:.0f} s")
    return summarize(out_dir, info if git_checks else None, allow_mixed_hardware)


def missing_runs(seeds, arms, out_dir):
    out = []
    for s in seeds:
        for a in arms:
            cfg = pilot_config(s, a, out_dir)
            if not run_is_complete(run_dir_of(cfg), cfg):
                out.append((s, a))
    return out


def _json_or_problem(path, tag, problems):
    try:
        return json.loads(Path(path).read_text())
    except json.JSONDecodeError as e:
        problems.append(f"{tag}: {Path(path).name} is not valid JSON ({path}: {e})")
        return None


def consistency_problems(seed_runs: dict, keys) -> list[str]:
    """For ``{(seed, arm): record}``, one message per key whose value differs between the arms
    of a seed."""
    out = []
    for s in sorted({k[0] for k in seed_runs}):
        runs = {a: rec for (s2, a), rec in seed_runs.items() if s2 == s}
        for key in keys:
            vals = {a: rec.get(key) for a, rec in runs.items()}
            if len({json.dumps(v, sort_keys=True) for v in vals.values()}) > 1:
                out.append(f"seed {s}: arms differ in {key}: {vals}")
    return out


def validate_runs(out_dir, git_info=None, allow_mixed_hardware=False):
    """``(problems, provenance per run, mixed-hardware notes)``; no problems means the 15 runs
    are sound."""
    problems, provs, datas = [], {}, {}
    for s in PILOT_SEEDS:
        for a in ARMS:
            cfg = pilot_config(s, a, out_dir)
            d, tag = run_dir_of(cfg), f"{a}_s{s}"
            cp = d / "config.json"
            if not cp.exists():
                problems.append(f"{tag}: config.json missing")
            elif (got := _json_or_problem(cp, tag, problems)) is not None:
                got = {k: v for k, v in got.items() if k != "out_dir"}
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
            dp = d / "data.json"
            if not dp.exists():
                problems.append(f"{tag}: data.json missing")
            elif (data := _json_or_problem(dp, tag, problems)) is not None:
                datas[(s, a)] = data
            pp = d / "provenance.json"
            if not pp.exists():
                problems.append(f"{tag}: provenance.json missing")
                continue
            if (prov := _json_or_problem(pp, tag, problems)) is not None:
                provs[(s, a)] = prov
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
    problems += consistency_problems(datas, DATA_KEYS)
    mixed = consistency_problems(provs, HARDWARE_KEYS)
    if not allow_mixed_hardware:
        problems += [m + " (all arms of a seed must run on one machine; --allow-mixed-hardware "
                     "overrides and records it)" for m in mixed]
        mixed = []
    return problems, provs, mixed


def summarize(out_dir="runs", git_info=None, allow_mixed_hardware=False):
    miss = missing_runs(PILOT_SEEDS, ARMS, out_dir)
    if miss:
        print("missing or incomplete runs: " + ", ".join(f"{a}_s{s}" for s, a in miss))
        return None
    problems, provs, mixed = validate_runs(out_dir, git_info, allow_mixed_hardware)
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
               "frozen_config": frozen, "provenance": provenance, "mixed_hardware": mixed}
    for m in mixed:
        print("WARNING (allowed by --allow-mixed-hardware): " + m)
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
    p.add_argument("--allow-mixed-hardware", action="store_true",
                   help="accept arms of a seed run on different GPUs or library versions "
                        "(recorded in summary.json)")
    a = p.parse_args(argv)
    try:
        kw = {"allow_mixed_hardware": True} if a.allow_mixed_hardware else {}
        g = run_pilot(a.seeds, a.arms, a.out_dir, summarize_only=a.summarize_only, **kw)
    except ValueError as e:
        raise SystemExit(str(e))
    if a.summarize_only and g is None:
        raise SystemExit(1)
    return g


if __name__ == "__main__":
    main()
