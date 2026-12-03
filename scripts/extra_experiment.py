"""Extra arms on main seeds: sb64, vote_referee, fedmgda, fedprox, against the published 50 runs.

Every config is ``main_experiment.main_config`` with only the declared differences
(docs/superpowers/specs/2026-12-03-extra-arms-design.md, section 6.7): ``sb64`` sets
``score_batch=64`` on arm B; ``vote_referee`` and ``fedmgda`` set the arm; ``fedprox`` sets the
arm and ``mu`` from docs/midway/fedprox_mu.json; a canary changes nothing but the name.

The FedProx ``mu`` is picked first on dev seeds 200 and 201 (``run_dev_grid``) with the rule
fixed in the spec before any run; the team leader copies runs/extra_dev/summary.json to
docs/midway/fedprox_mu.json and commits it.
"""
from __future__ import annotations

import importlib.util
import json
import math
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
