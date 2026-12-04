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
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from referee import engine  # noqa: E402
from referee.audit import read_audit  # noqa: E402
from referee.config import RunConfig  # noqa: E402
from referee.metrics import bootstrap_ci, paired_wins  # noqa: E402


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
# Amended 4 Dec (docs/midway/notes.md): seeds 5-9's new runs may come from another host than their
# published runs; the GPU model and library versions must still match, and the summary lists them.
OTHER_HOST_SEEDS = (5, 6, 7, 8, 9)


def _machine_keys(seed: int) -> tuple[str, ...]:
    return tuple(k for k in MACHINE_KEYS if not (k == "hostname" and seed in OTHER_HOST_SEEDS))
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
        for k in _machine_keys(seed):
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


GOLDEN_RECORDER = Path("tests") / "golden" / "record.py"


def golden_differences(old: dict, new: dict) -> list[str]:
    """Problems between a golden trace recorded at ``PUBLISHED_HEAD`` and one at the current commit.

    Arms are compared through their JSON text, so the comparison is exact and a NaN equals itself.
    """
    problems = []
    if not str(old.get("commit", "")).startswith(PUBLISHED_HEAD):
        problems.append(f"the reference trace was recorded at {old.get('commit')!r}, not at {PUBLISHED_HEAD[:7]}")
    old_arms, new_arms = old.get("arms", {}), new.get("arms", {})
    for arm in sorted(set(old_arms) | set(new_arms)):
        if json.dumps(old_arms.get(arm), sort_keys=True) != json.dumps(new_arms.get(arm), sort_keys=True):
            problems.append(f"{arm}: the trace differs from {PUBLISHED_HEAD[:7]}'s")
    return problems


def _record_golden(cwd: Path, out: Path) -> dict:
    r = subprocess.run([sys.executable, str(GOLDEN_RECORDER), "--out", str(out)], cwd=cwd)
    if r.returncode != 0 or not out.exists():
        raise SystemExit(f"refusing to redo: could not record the golden trace in {cwd}")
    return json.loads(out.read_text())


def _golden_check() -> list[str]:
    """Record the six existing arms' golden trace at ``PUBLISHED_HEAD`` and at this commit, on
    this machine, and return how they differ (empty: identical).

    Comparing two recordings made here, instead of against the stored fixture, keeps the check
    exact on any machine: a different CPU changes the last digits of both recordings alike.
    """
    if importlib.util.find_spec("pytest") is None:
        raise SystemExit(f"refusing to redo: pytest is not installed for {sys.executable}, so the "
                         "golden trace cannot be recorded (install it from requirements.lock.txt)")
    with tempfile.TemporaryDirectory(prefix="golden_") as tmp:
        tmp = Path(tmp)
        tree = tmp / "published"
        if subprocess.run(["git", "worktree", "add", "--detach", str(tree), PUBLISHED_HEAD], cwd=ROOT).returncode:
            raise SystemExit(f"refusing to redo: could not check out {PUBLISHED_HEAD[:7]} in a temporary worktree "
                             "(a full clone is needed)")
        try:
            shutil.copytree(ROOT / "tests" / "golden", tree / "tests" / "golden", dirs_exist_ok=True)
            print(f"recording the golden trace at {PUBLISHED_HEAD[:7]} and at this commit, on this machine ...",
                  flush=True)
            old = _record_golden(tree, tmp / "published.json")
            new = _record_golden(ROOT, tmp / "current.json")
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(tree)], cwd=ROOT)
    return golden_differences(old, new)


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
    golden = _golden_check()
    if golden:
        raise SystemExit("refusing to redo: the golden trace at this commit differs from "
                         f"{PUBLISHED_HEAD[:7]}'s on this machine, so an existing arm would compute "
                         "something different:\n  " + "\n  ".join(golden))
    old = _old_head(label, seeds, out_dir)
    head = _current_head()
    if old == head:
        raise SystemExit(f"refusing to redo {label}: nothing changed, its runs are already at the current "
                         f"commit {head[:7]} (to resume an interrupted redo, run --seeds)")
    moved = redo_arm(label, seeds, out_dir, old)
    run_seeds(seeds, out_dir, base_factory, git_checks, mu_file, now)
    return moved


# --- summary (spec 6.7 "Refusals at summary", "Summary", "Canary result"; spec 7) ------------

NOTES = (
    "Nothing is a claim.",
    "The Round 1 claim stays \"not met\".",
    "The five intervals are descriptive and not corrected for multiple comparisons.",
    "fedmgda is \"the simple version on trainer updates, not the oracle-gradient version\".",
    "fedprox's mu was picked on dev seeds only.",
    "HO-FL and the server-held validation set remain not built.",
    "sb64, declared limits: the monitor batch is also 64; training batches differ from B's run of the "
    "same seed. Pairing by seed is kept because the data split, the model initialisation and the test "
    "sets are identical per seed.",
    "sb64, declared limit: the agreement check between 4-bit and full-precision scores was run at "
    "score_batch 128 (runs/agreement_sb128.log; the pilot then used 256). There is no agreement record "
    "at 64, and sb64 is not gated on one. Its result therefore includes any extra disagreement of 4-bit "
    "scores at the smaller batch; that is part of what the ablation measures, and it is stated with the "
    "result.",
)
AUDITED_LABELS = ("vote_referee", "fedmgda")
PUBLISHED_USED = (mx.B, "fedavg")


def _loss_table(run_dir) -> np.ndarray:
    return np.array([r["test_loss"] for r in pilot._read_metrics(run_dir)], dtype=float)


def canary_result(new_dir, old_dir) -> dict:
    """A canary run against the published run of the same arm and seed."""
    new, old = _loss_table(new_dir), _loss_table(old_dir)
    if new.shape != old.shape:
        raise SystemExit(f"refusing: canary {new_dir} has test losses of shape {new.shape}, "
                         f"the published run {old_dir} {old.shape}")
    return {"identical": bool(np.array_equal(new, old)),
            "max_abs_diff": float(np.max(np.abs(new - old))),
            "worst_measure_diff": float(pilot.worst_loss_of(new_dir) - pilot.worst_loss_of(old_dir))}


def _finite(x):
    return x if x is not None and math.isfinite(x) else None


def _loss_state(d: Path, n_devices: int) -> str:
    """'ok', 'nonfinite' (a failed run) or 'missing: ...' (a refusal)."""
    nonfinite = False
    for row in pilot._read_metrics(d):
        tl = row.get("test_loss")
        if not isinstance(tl, list) or len(tl) != n_devices or \
                any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in tl):
            return f"missing: round {row.get('round')} has a missing test loss ({tl!r})"
        nonfinite = nonfinite or not all(math.isfinite(x) for x in tl)
    return "nonfinite" if nonfinite else "ok"


def _summary_runs(out_dir: Path, mu: float) -> dict:
    """``{tag: (group, seed, cfg)}`` for the 40 new runs, the 4 canaries and the published B and fedavg runs."""
    runs = {}
    for s in mx.SEEDS:
        for label in LABELS:
            runs[f"{label}_s{s}"] = (label, s, extra_config(label, s, out_dir, mu=mu))
    for s in CANARY_SEEDS:
        for arm in CANARY_ARMS:
            runs[f"canary_{arm}_s{s}"] = ("canary", s, canary_config(arm, s, out_dir))
    for s in mx.SEEDS:
        for arm in PUBLISHED_USED:
            runs[f"main/{arm}_s{s}"] = ("published", s, mx.main_config(s, arm, out_dir))
    return runs


def _summary_problems(runs: dict) -> tuple[list[str], dict, list[str]]:
    problems, provs, datas, failed = [], {}, {}, []
    for tag, (group, s, cfg) in runs.items():
        d = Path(cfg.out_dir) / cfg.name
        got = {k: v for k, v in pilot.read_json(d / "config.json", f"run {tag} config.json").items()
               if k != "out_dir"} if (d / "config.json").exists() else None
        if got is None:
            problems.append(f"{tag}: config.json missing")
        elif pilot.diff_keys(got, pilot.cfg_dict(cfg)):
            problems.append(f"{tag}: config differs from the declared config in "
                            f"{pilot.diff_keys(got, pilot.cfg_dict(cfg))}")
        state = _loss_state(d, cfg.n_devices)
        if state.startswith("missing"):
            problems.append(f"{tag}: {state}")
        elif state == "nonfinite":
            if group == "published":
                problems.append(f"{tag}: published run has a non-finite test loss")
            else:
                failed.append(tag)
        for name, store in (("provenance.json", provs), ("data.json", datas)):
            p = d / name
            if not p.exists():
                problems.append(f"{tag}: {name} missing")
            else:
                store[tag] = pilot.read_json(p, f"run {tag} {name}")

    for tag, (group, s, _) in runs.items():
        prov = provs.get(tag)
        if prov is None:
            continue
        if group == "published":          # head and dirty: _published_problems, over all 50
            continue
        if prov.get("dirty"):
            problems.append(f"{tag}: run started with a dirty tree: {prov['dirty']!r}")
        ref = f"main/{mx.B}_s{s}"
        if ref in provs:
            for k in _machine_keys(s):
                if prov.get(k) != provs[ref].get(k):
                    problems.append(f"{tag}: {k}={prov.get(k)!r} differs from {ref} ({provs[ref].get(k)!r})")
        if tag in datas and ref in datas:
            keys = [k for k in pilot.DATA_KEYS if json.dumps(datas[tag].get(k), sort_keys=True)
                    != json.dumps(datas[ref].get(k), sort_keys=True)]
            if keys:
                problems.append(f"{tag}: data.json differs from {ref} in {keys}")

    for tag, (group, s, cfg) in runs.items():
        if group in AUDITED_LABELS and tag not in failed and not (Path(cfg.out_dir) / cfg.name / "audit.jsonl").exists():
            problems.append(f"{tag}: audit.jsonl missing (needed for the {group} soundness line)")
    for label in LABELS:
        heads = {provs[t].get("head") for t, (g, _, _) in runs.items() if g == label and t in provs}
        trees = {_referee_tree(str(h)) for h in heads} if len(heads) > 1 else set()
        if None in trees or len(trees) > 1:
            problems.append(f"the 10 {label} runs are not all at one commit, and referee/ is not identical "
                            f"at their commits: {sorted(map(str, heads))}")
    for s in CANARY_SEEDS:
        heads = {provs[t].get("head") for t, (g, s2, _) in runs.items() if g == "canary" and s2 == s and t in provs}
        if len(heads) > 1:
            problems.append(f"the two canaries of seed {s} (one machine) are not at one commit: "
                            f"{sorted(map(str, heads))}")
    return problems, provs, failed


def _referee_tree(head: str) -> str | None:
    """Git tree hash of ``referee/`` at ``head`` (None if unknown): equal hashes mean identical arm code."""
    r = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{head}:referee"], cwd=ROOT,
                       capture_output=True, text=True)
    return r.stdout.strip() or None if r.returncode == 0 else None


def _published_problems(out_dir: Path) -> list[str]:
    """Every published run (all five arms, seeds 0-9) must be at the published commit, from a clean tree."""
    problems = []
    for s in mx.SEEDS:
        for arm in mx.ARMS:
            tag = f"main/{arm}_s{s}"
            p = out_dir / "main" / f"{arm}_s{s}" / "provenance.json"
            if not p.exists():
                problems.append(f"{tag}: provenance.json missing; published runs must all be at "
                                f"{PUBLISHED_HEAD[:7]} ({PUBLISHED_HEAD})")
                continue
            prov = pilot.read_json(p, f"published run {tag} provenance.json")
            if prov.get("head") != PUBLISHED_HEAD:
                problems.append(f"{tag}: published run is at commit {prov.get('head')!r}, not "
                                f"{PUBLISHED_HEAD[:7]} ({PUBLISHED_HEAD})")
            if prov.get("dirty"):
                problems.append(f"{tag}: published run started with a dirty tree: {prov['dirty']!r}")
    return problems


def _compare(ours, theirs) -> dict:
    """Paired over the seeds where both values exist: wins = ours strictly lower; diff = theirs - ours."""
    pairs = [(a, b) for a, b in zip(ours, theirs) if a is not None and b is not None]
    if not pairs:
        return {"wins": 0, "n": 0, "mean_diff": None, "ci_95": None}
    a, b = np.array(pairs, dtype=float).T
    diff = b - a
    return {"wins": paired_wins(a, b), "n": len(pairs), "mean_diff": float(diff.mean()),
            "ci_95": list(bootstrap_ci(diff))}


def _audit(d: Path) -> list[dict] | None:
    p = d / "audit.jsonl"
    return read_audit(p) if p.exists() else None


def summarize(out_dir, mu_file=MU_FILE) -> dict | None:
    out_dir = Path(out_dir)
    mu = read_mu(mu_file)
    runs = _summary_runs(out_dir, mu)
    missing = [t for t, (_, _, cfg) in runs.items() if not pilot.run_is_complete(Path(cfg.out_dir) / cfg.name, cfg)]
    if missing:
        print(f"missing or incomplete runs ({len(missing)}): " + ", ".join(missing))
        return None
    problems, provs, failed = _summary_problems(runs)
    problems = _published_problems(out_dir) + problems
    if problems:
        print("REFUSING TO SUMMARIZE; problems found:")
        for p in problems:
            print("  - " + p)
        raise SystemExit(1)

    def d(tag):
        cfg = runs[tag][2]
        return Path(cfg.out_dir) / cfg.name

    seeds = list(mx.SEEDS)
    worst = {l: [None if f"{l}_s{s}" in failed else _finite(pilot.worst_loss_of(d(f"{l}_s{s}"))) for s in seeds]
             for l in LABELS}
    acc = {l: [None if f"{l}_s{s}" in failed else _finite(mx.mean_acc_of(d(f"{l}_s{s}"))) for s in seeds]
           for l in LABELS}
    published = {a: [pilot.worst_loss_of(d(f"main/{a}_s{s}")) for s in seeds] for a in PUBLISHED_USED}
    pub_acc = {a: [_finite(mx.mean_acc_of(d(f"main/{a}_s{s}"))) for s in seeds] for a in PUBLISHED_USED}
    b_vs = {l: _compare(published[mx.B], worst[l]) for l in LABELS}
    fp = _compare(worst["fedprox"], published["fedavg"])
    fp = {**fp, "mean_diff": None if fp["mean_diff"] is None else -fp["mean_diff"],
          "ci_95": None if fp["ci_95"] is None else sorted(-x for x in fp["ci_95"])}
    gap, gap_n = {}, {}
    for l in LABELS:
        pairs = [(a, f) for a, f, w in zip(acc[l], pub_acc["fedavg"], worst[l])
                 if a is not None and f is not None and w is not None]
        gap_n[l] = len(pairs)
        gap[l] = 100 * float(np.mean([a - f for a, f in pairs])) if pairs else None

    canary, canary_heads = {}, {}
    for s in CANARY_SEEDS:
        canary_heads[f"s{s}"] = provs[f"canary_{CANARY_ARMS[0]}_s{s}"].get("head")
        for arm in CANARY_ARMS:
            tag = f"canary_{arm}_s{s}"
            if tag in failed:
                canary[f"{arm}_s{s}"] = {"identical": False, "max_abs_diff": None, "worst_measure_diff": None}
            else:
                canary[f"{arm}_s{s}"] = canary_result(d(tag), d(f"main/{arm}_s{s}"))

    forced, n_rounds = [], 0
    for s in seeds:
        recs = _audit(d(f"vote_referee_s{s}"))
        forced.append(None if recs is None else sum(1 for r in recs if r.get("forced") is True))
        n_rounds += 0 if recs is None else len(recs)
    ratios, ratio_excluded = [], 0
    for s in seeds:
        for r in _audit(d(f"fedmgda_s{s}")) or []:
            u, m = r.get("update_norm"), r.get("median_norm")
            ok = all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (u, m))
            if ok and m != 0 and math.isfinite(u / m):
                ratios.append(u / m)
            else:
                ratio_excluded += 1
    void_dir = out_dir / "extra_void"
    voided = sorted(p.name for p in void_dir.iterdir() if p.is_dir()) if void_dir.exists() else []
    def _label_heads(l):
        hs = sorted({str(provs[f"{l}_s{s}"].get("head")) for s in seeds})
        return hs[0] if len(hs) == 1 else hs
    heads = {"published": PUBLISHED_HEAD, **{l: _label_heads(l) for l in LABELS}, "canary": canary_heads}
    other_host = sorted({s for t, (g, s, _) in runs.items() if g != "published" and t in provs
                         and provs[t].get("hostname") != provs.get(f"main/{mx.B}_s{s}", {}).get("hostname")})

    fmt = lambda v, w=14: f"{'failed':>{w}}" if v is None else f"{v:>{w}.4f}"
    cols = [mx.B, "fedavg", *LABELS]
    print(f"{'seed':>5} " + " ".join(f"{c:>22}" for c in cols))
    for i, s in enumerate(seeds):
        vals = [published[mx.B][i], published["fedavg"][i]] + [worst[l][i] for l in LABELS]
        print(f"{s:>5} " + " ".join(fmt(v, 22) for v in vals))
    mean_of = lambda v: float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None
    n_of = lambda v: sum(x is not None for x in v)
    col_vals = [published[mx.B], published["fedavg"], *worst.values()]
    print(f"{'mean':>5} " + " ".join(fmt(mean_of(v), 22) for v in col_vals))
    print(f"{'n':>5} " + " ".join(f"{n_of(v):>22}" for v in col_vals))
    ci = lambda c: "n/a" if c["ci_95"] is None else f"{c['ci_95'][0]:+.4f} to {c['ci_95'][1]:+.4f}"
    md = lambda c: "n/a" if c["mean_diff"] is None else f"{c['mean_diff']:+.4f}"
    for l in LABELS:
        c = b_vs[l]
        print(f"B lower than {l} on {c['wins']} of {c['n']} seeds; mean ({l} - B) {md(c)} "
              f"(95% bootstrap CI {ci(c)})")
    print(f"fedprox lower than fedavg on {fp['wins']} of {fp['n']} seeds; mean (fedprox - fedavg) {md(fp)} "
          f"(95% bootstrap CI {ci(fp)})")
    print("mean accuracy, last 3 rounds: " + ", ".join(
        (f"{l} {100 * mean_of(acc[l]):.2f}%" if n_of(acc[l]) else f"{l} n/a") + f" (n={n_of(acc[l])})"
        for l in LABELS))
    print("accuracy gap to fedavg: " + ", ".join(
        f"{l} {'n/a' if gap[l] is None else f'{gap[l]:+.2f}'} points (n={gap_n[l]})" for l in LABELS))
    for k, c in canary.items():
        print(f"canary {k}: identical {c['identical']}, max abs diff {c['max_abs_diff']}, "
              f"worst-measure diff {c['worst_measure_diff']}")
    total = sum(x for x in forced if x is not None)
    print(f"vote_referee forced rounds per seed {forced}; total {total} of {n_rounds}")
    ratio = float(np.mean(ratios)) if ratios else None
    n_ratio_rounds = len(ratios) + ratio_excluded
    print(f"fedmgda mean update_norm / median_norm: {ratio} over {len(ratios)} of {n_ratio_rounds} rounds "
          f"({ratio_excluded} excluded: median_norm 0 or a non-finite norm)")
    print(f"failed runs: {failed or 'none'}; voided runs: {voided or 'none'}")
    print("commits: " + ", ".join(f"{k} {v}" for k, v in heads.items()))
    for n in NOTES:
        print(n)

    summary = {"seeds": seeds, "labels": list(LABELS), "worst": worst, "accuracy": acc,
               "published": published, "b_vs": b_vs, "fedprox_vs_fedavg": fp,
               "accuracy_gap_vs_fedavg_points": gap, "accuracy_gap_n": gap_n, "canary": canary,
               "forced_rounds": {"per_seed": forced, "total": total, "rounds": n_rounds},
               "fedmgda_norm_ratio": ratio, "fedmgda_norm_ratio_rounds": len(ratios),
               "fedmgda_norm_ratio_excluded": ratio_excluded, "failed_runs": failed, "voided_runs": voided, "heads": heads,
               "other_host_seeds": other_host,
               "chosen_mu": mu, "dev_grid": json.loads(Path(mu_file).read_text()), "notes": list(NOTES),
               "provenance": provs}
    path = out_dir / "extra" / "summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f"wrote {path}")
    return summary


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
        out = summarize(out_dir, mu_file)
        if out is None:
            raise SystemExit(1)
        return out
    if a.redo_arm is not None:
        redo(a.redo_arm, a.seeds, out_dir, base_factory, git_checks, mu_file)
    else:
        run_seeds(a.seeds, out_dir, base_factory, git_checks, mu_file)
    print("this machine's seeds are done; copy runs/extra/ to one machine and run --summarize-only "
          "once all 40 runs and both machines' canaries are there")
    return None


if __name__ == "__main__":
    main()
