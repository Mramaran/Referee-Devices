"""Extra arms on main seeds: sb64, vote_referee, fedmgda, fedprox, against the published 50 runs.

Every config is ``main_experiment.main_config`` with only the declared differences
(docs/superpowers/specs/2026-12-03-extra-arms-design.md, section 6.7): ``sb64`` sets
``score_batch=64`` on arm B; ``vote_referee`` and ``fedmgda`` set the arm; ``fedprox`` sets the
arm and ``mu`` from docs/midway/fedprox_mu.json; a canary changes nothing but the name.

The FedProx ``mu`` is picked first on dev seeds 200 and 201 (``run_dev_grid``) with the rule
fixed in the spec before any run; the team leader copies runs/extra_dev/summary.json to
docs/midway/fedprox_mu.json and commits it.

Modes: ``--dev-grid``; ``--seeds 5,6,7,8,9`` (this machine's canary seed first if listed, then
seed by seed the four labels); ``--redo-arm LABEL --seeds ...`` after a bug fix in one arm;
``--summarize-only``. Every refusal comes before any run; ``runs/main/`` is only read.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from referee import engine  # noqa: E402
from referee.config import RunConfig  # noqa: E402


def _load(module_name: str, file_name: str):
    spec = importlib.util.spec_from_file_location(module_name, Path(__file__).resolve().parent / file_name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pilot = _load("_pilot_for_extra", "pilot.py")
mx = _load("_main_experiment_for_extra", "main_experiment.py")

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_HEAD = "8fb60172de26f6961cc1d30bd8ab4cc237426fea"
MU_GRID = (0.01, 0.1, 1.0)
DEV_SEEDS = (200, 201)
LABELS = ("sb64", "vote_referee", "fedmgda", "fedprox")
CANARY_ARMS = ("superquantile_referee", "fedavg")
CANARY_SEEDS = (0, 5)
MU_FILE = ROOT / "docs" / "midway" / "fedprox_mu.json"
GUARDED_PATHS = ("referee", ":(exclude)referee/flower_app", "scripts/extra_experiment.py",
                 "scripts/main_experiment.py", "scripts/pilot.py", "pyproject.toml",
                 "requirements.lock.txt", "docs/midway/fedprox_mu.json")
MACHINE_KEYS = ("hostname",) + tuple(pilot.HARDWARE_KEYS)
MU_RULE = ("The `mu` with the lowest worst-device test loss (mean of the last 3 rounds) averaged over "
           "the two dev seeds. A tie goes to the smaller `mu`. The chosen value is used on seeds 0-9 "
           "whatever it looks like against `fedavg`. If a dev run is missing or has a non-finite loss, "
           "no `mu` is chosen and the script stops.")


def extra_config(label: str, seed: int, out_dir, mu: float | None = None) -> RunConfig:
    if label not in LABELS:
        raise SystemExit(f"refusing: unknown label {label!r}; labels are {', '.join(LABELS)}")
    base = mx.main_config(seed, mx.B, out_dir)
    name = f"extra/{label}_s{seed}"
    if label == "sb64":
        return RunConfig.from_dict({**base.as_dict(), "name": name, "score_batch": 64})
    if label == "fedprox":
        if mu is None:
            raise SystemExit("refusing: the fedprox config needs mu (from docs/midway/fedprox_mu.json)")
        return RunConfig.from_dict({**base.as_dict(), "name": name, "arm": "fedprox", "mu": float(mu)})
    return RunConfig.from_dict({**base.as_dict(), "name": name, "arm": label})


def canary_config(arm: str, seed: int, out_dir) -> RunConfig:
    base = mx.main_config(seed, arm, out_dir)
    return RunConfig.from_dict({**base.as_dict(), "name": f"extra/canary_{arm}_s{seed}"})


def dev_config(mu: float, seed: int, out_dir) -> RunConfig:
    base = mx.main_config(seed, mx.B, out_dir)
    return RunConfig.from_dict({**base.as_dict(), "name": "extra_dev/fedprox_mu%g_s%d" % (mu, seed),
                                "arm": "fedprox", "mu": float(mu)})


def choose_mu(worst: dict[float, list[float]]) -> float:
    """Apply the declared picking rule to worst-device losses per grid value (one per dev seed)."""
    if sorted(worst) != sorted(MU_GRID):
        raise SystemExit(f"refusing to choose mu: need worst-device losses for every grid value "
                         f"{list(MU_GRID)}, got {sorted(worst)}")
    for mu in MU_GRID:
        vals = worst[mu]
        if len(vals) != len(DEV_SEEDS):
            raise SystemExit(f"refusing to choose mu: mu={mu:g} has {len(vals)} worst-device losses, "
                             f"need one per dev seed {list(DEV_SEEDS)}")
        for i, v in enumerate(vals):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise SystemExit(f"refusing to choose mu: mu={mu:g} has a non-finite worst-device loss "
                                 f"({v}) on seed position {i}")
    means = {mu: sum(worst[mu]) / len(worst[mu]) for mu in MU_GRID}
    return min(sorted(MU_GRID), key=lambda mu: means[mu])   # min keeps the first (smaller) on a tie


def read_mu(path=MU_FILE) -> float:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"refusing: {path} not found. Run the FedProx dev grid (--dev-grid) first and "
                         "commit its chosen mu as docs/midway/fedprox_mu.json")
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise SystemExit(f"refusing: {path} (fedprox_mu) is not valid JSON ({e})")
    if not isinstance(data, dict) or "chosen_mu" not in data:
        raise SystemExit(f"refusing: {path} (fedprox_mu) has no 'chosen_mu' key")
    mu = data["chosen_mu"]
    if isinstance(mu, bool) or not isinstance(mu, (int, float)):
        raise SystemExit(f"refusing: chosen_mu in {path} is not a number: {mu!r}")
    if float(mu) not in MU_GRID:
        raise SystemExit(f"refusing: chosen_mu {mu!r} in {path} is not one of the grid values {list(MU_GRID)}")
    return float(mu)


def _check_existing(d: Path, cfg: RunConfig) -> None:
    cp = d / "config.json"
    if cp.exists():
        old = {k: v for k, v in pilot.read_json(cp, f"run {cfg.name} config.json").items() if k != "out_dir"}
        keys = pilot.diff_keys(old, pilot.cfg_dict(cfg))
        if keys:
            raise SystemExit(f"refusing: {cp} differs from the declared config in {keys}. "
                             "Never rerun with changed settings.")


def _git_info() -> dict:
    dirty = pilot._git("status", "--porcelain", "--", *GUARDED_PATHS)
    mx.check_clean_tree(dirty)
    return {"head": pilot._git("rev-parse", "HEAD").strip(), "dirty": dirty}


def _worst(d: Path, cfg: RunConfig) -> float:
    try:
        return float(pilot.worst_loss_of(d))
    except (OSError, TypeError, ValueError, KeyError) as e:
        raise SystemExit(f"refusing to choose mu: cannot read the worst-device loss of {cfg.name} ({e})")


def run_dev_grid(out_dir, base_factory=None, git_checks=True) -> dict:
    info = _git_info() if git_checks else {"head": None, "dirty": ""}
    out_dir = Path(out_dir)
    cfgs = {(mu, s): dev_config(mu, s, out_dir) for mu in MU_GRID for s in DEV_SEEDS}
    for cfg in cfgs.values():          # refuse changed settings before spending any GPU time
        _check_existing(Path(cfg.out_dir) / cfg.name, cfg)
    print(f"commit: {info['head']}")

    worst = {mu: [] for mu in MU_GRID}
    for (mu, s), cfg in cfgs.items():
        d = Path(cfg.out_dir) / cfg.name
        if pilot.run_is_complete(d, cfg):
            print(f"skip (complete): {cfg.name}", flush=True)
        else:
            d.mkdir(parents=True, exist_ok=True)
            (d / "provenance.json").write_text(json.dumps(
                pilot.collect_provenance({**info, "freeze_sha": info["head"]}), indent=2))
            print(f"run: {cfg.name}", flush=True)
            t0 = time.perf_counter()
            engine.run(cfg, base_factory)
            if not pilot.run_is_complete(d, cfg):
                raise SystemExit(f"refusing to choose mu: {cfg.name} did not finish")
            print(f"done: {cfg.name} in {time.perf_counter() - t0:.0f} s", flush=True)
        worst[mu].append(_worst(d, cfg))

    print(f"{'mu':>6} " + " ".join(f"{f's{s}':>10}" for s in DEV_SEEDS) + f" {'mean':>10}")
    for mu in MU_GRID:
        print(f"{mu:>6g} " + " ".join(f"{v:>10.4f}" for v in worst[mu])
              + f" {sum(worst[mu]) / len(worst[mu]):>10.4f}")
    chosen = choose_mu(worst)
    print(f"chosen mu: {chosen:g}")

    summary = {"chosen_mu": chosen, "grid": list(MU_GRID), "seeds": list(DEV_SEEDS),
               "worst": {str(mu): worst[mu] for mu in MU_GRID}, "rule": MU_RULE,
               "measure": "worst-device test loss over all devices, mean of the last 3 rounds",
               "head": info["head"],
               "settings": {k: v for k, v in pilot.cfg_dict(next(iter(cfgs.values()))).items()
                            if k not in ("name", "seed", "mu")}}
    path = out_dir / "extra_dev" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f"wrote {path}")
    return summary


# --- main seeds: canary, the four labels, refusals before any run ---------------------------

def check_seeds(seeds) -> None:
    if not seeds:
        raise SystemExit("refusing: no seeds given")
    bad = [s for s in seeds if s not in mx.SEEDS]
    if bad:
        raise SystemExit(f"refusing seeds {bad}: the extra experiment uses main seeds 0-9 only")
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"refusing seeds {list(seeds)}: a seed is listed twice")


def machine_problems(seed: int, out_dir, now: dict) -> list[str]:
    """Why ``seed``'s published runs cannot be compared with a run on this machine now."""
    problems = []
    for arm in mx.ARMS:
        cfg = mx.main_config(seed, arm, out_dir)
        d, tag = Path(cfg.out_dir) / cfg.name, f"{arm}_s{seed}"
        if not pilot.run_is_complete(d, cfg):
            problems.append(f"seed {seed}: published run main/{tag} is not complete on this machine ({d})")
            continue
        pp = d / "provenance.json"
        if not pp.exists():
            problems.append(f"seed {seed}: published run main/{tag} has no provenance.json")
            continue
        prov = pilot.read_json(pp, f"published run main/{tag} provenance.json")
        for k in MACHINE_KEYS:
            if prov.get(k) != now.get(k):
                problems.append(f"seed {seed}: main/{tag} ran with {k}={prov.get(k)!r}, "
                                f"this machine has {k}={now.get(k)!r}")
    return problems


def plan_for(seeds: list[int], out_dir, mu: float) -> list[RunConfig]:
    cfgs = [canary_config(arm, s, out_dir) for s in seeds if s in CANARY_SEEDS for arm in CANARY_ARMS]
    return cfgs + [extra_config(label, s, out_dir, mu=mu) for s in seeds for label in LABELS]


def _preflight(seeds, out_dir, git_checks, mu_file, now) -> tuple[dict, float, list[RunConfig]]:
    """Every refusal of spec 6.7 that comes before a run, in order; nothing is written."""
    check_seeds(seeds)
    info = _git_info() if git_checks else {"head": None, "dirty": ""}
    mu = read_mu(mu_file)
    now = pilot.collect_provenance(pilot.NO_GIT) if now is None else now
    problems = [m for s in seeds for m in machine_problems(s, out_dir, now)]
    if problems:
        raise SystemExit("refusing: these seeds cannot run here (their five published runs/main/ "
                         "folders must be complete on this machine and from this hostname, GPU and "
                         "library versions):\n  " + "\n  ".join(problems))
    cfgs = plan_for(list(seeds), out_dir, mu)
    for cfg in cfgs:              # refuse changed settings before spending any GPU time
        _check_existing(Path(cfg.out_dir) / cfg.name, cfg)
    return info, mu, cfgs


def run_seeds(seeds, out_dir, base_factory=None, git_checks=True, mu_file=MU_FILE, now=None) -> None:
    out_dir = Path(out_dir)
    info, mu, cfgs = _preflight(seeds, out_dir, git_checks, mu_file, now)
    print(f"commit: {info['head']}; fedprox mu: {mu:g}")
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
        engine.run(cfg, base_factory)
        if not pilot.run_is_complete(d, cfg):
            raise SystemExit(f"refusing to continue: {cfg.name} did not finish")
        print(f"done: {cfg.name} in {time.perf_counter() - t0:.0f} s", flush=True)


# --- redo one arm after a bug fix (spec 6.7, "When something goes wrong") ------------------

def _check_label(label: str) -> None:
    if label not in LABELS:
        raise SystemExit(f"refusing: unknown label {label!r} for --redo-arm; labels are {', '.join(LABELS)} "
                         "(canaries are never redone)")


def redo_arm(label: str, seeds, out_dir, old_head: str) -> list[Path]:
    """Move ``runs/extra/<label>_s<seed>/`` to ``runs/extra_void/<label>_s<seed>__<old_head[:7]>/``."""
    _check_label(label)
    out_dir = Path(out_dir)
    moves = []
    for s in seeds:
        src = out_dir / "extra" / f"{label}_s{s}"
        dst = out_dir / "extra_void" / f"{label}_s{s}__{old_head[:7]}"
        if not src.exists():
            continue
        if dst.exists():
            raise SystemExit(f"refusing: {dst} already exists; a void folder is never overwritten")
        moves.append((src, dst))
    for src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
        print(f"void: {src} -> {dst}", flush=True)
    return [dst for _, dst in moves]


def _current_head() -> str:
    return pilot._git("rev-parse", "HEAD").strip()


def _golden_test_passes() -> bool:
    print("running tests/test_golden.py at this commit ...", flush=True)
    return subprocess.run([sys.executable, "-m", "pytest", "tests/test_golden.py", "-q"], cwd=ROOT).returncode == 0


def _old_head(label: str, seeds, out_dir) -> str:
    heads = {}
    for s in seeds:
        p = Path(out_dir) / "extra" / f"{label}_s{s}" / "provenance.json"
        if p.exists():
            heads[s] = pilot.read_json(p, f"run extra/{label}_s{s} provenance.json").get("head")
    if not heads:
        raise SystemExit(f"refusing: no runs of {label} for seeds {list(seeds)} to redo")
    if len(set(heads.values())) > 1:
        raise SystemExit(f"refusing: the {label} runs come from different commits {heads}; "
                         "redo them by hand")
    head = next(iter(heads.values()))
    if not isinstance(head, str) or not head:
        raise SystemExit(f"refusing: the {label} runs record no commit ({head!r}) to name the void folders")
    return head


def redo(label: str, seeds, out_dir, base_factory=None, git_checks=True, mu_file=MU_FILE, now=None) -> list[Path]:
    _check_label(label)
    _preflight(seeds, out_dir, git_checks, mu_file, now)
    if not _golden_test_passes():
        raise SystemExit("refusing to redo: tests/test_golden.py fails at this commit, so an existing "
                         "arm would compute something different")
    old = _old_head(label, seeds, out_dir)
    head = _current_head()
    if old == head:
        raise SystemExit(f"refusing to redo {label}: nothing changed, its runs are already at the current "
                         f"commit {head[:7]} (to resume an interrupted redo, run --seeds)")
    moved = redo_arm(label, seeds, out_dir, old)
    run_seeds(seeds, out_dir, base_factory, git_checks, mu_file, now)
    return moved


def _csv_ints(s):
    return [int(x) for x in s.split(",") if x.strip()]


def main(argv=None, base_factory=None, git_checks=True, mu_file=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dev-grid", action="store_true", help="the six FedProx dev runs, then the chosen mu")
    p.add_argument("--seeds", type=_csv_ints, default=None,
                   help="comma-separated main seeds to run on this machine, e.g. 5,6,7,8,9")
    p.add_argument("--redo-arm", metavar="LABEL", default=None,
                   help="void that label's runs of --seeds (moved to runs/extra_void/) and rerun them")
    p.add_argument("--summarize-only", action="store_true", help="do not run; write runs/extra/summary.json")
    p.add_argument("--out-dir", default="runs")
    a = p.parse_args(argv)
    mu_file = MU_FILE if mu_file is None else mu_file
    if a.dev_grid and a.seeds is not None:
        raise SystemExit("refusing: --dev-grid takes no seeds argument (dev seeds are fixed: "
                         f"{list(DEV_SEEDS)})")
    if a.redo_arm is not None and a.seeds is None:
        raise SystemExit("refusing: --redo-arm needs --seeds (this machine's seeds of that arm)")
    if [a.dev_grid, a.seeds is not None, a.summarize_only].count(True) != 1:
        raise SystemExit("refusing: choose exactly one of --dev-grid, --seeds (optionally with --redo-arm), "
                         "--summarize-only")
    out_dir = pilot.resolve_out_dir(a.out_dir)
    print(f"out dir: {out_dir}")
    if a.dev_grid:
        return run_dev_grid(out_dir, base_factory, git_checks)
    if a.summarize_only:
        raise SystemExit("refusing: --summarize-only is not available in this version of the script")
    if a.redo_arm is not None:
        redo(a.redo_arm, a.seeds, out_dir, base_factory, git_checks, mu_file)
    else:
        run_seeds(a.seeds, out_dir, base_factory, git_checks, mu_file)
    print("this machine's seeds are done; copy runs/extra/ to one machine and run --summarize-only "
          "once all 40 runs and both machines' canaries are there")
    return None


if __name__ == "__main__":
    main()
