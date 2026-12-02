# Superquantile Fallback Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add two mixing arms that apply an update every round (`superquantile`, `superquantile_referee`) and a dev-seed bake-off script that picks one by a pre-written rule.

**Architecture:** Both arms plug into `referee.arms.aggregate`, next to the four existing arms; Propose, Score and Audit are untouched. `superquantile` computes weights from the trainers' own losses with a small pure helper in `referee/mix.py`. `superquantile_referee` is the existing linear program with `sum(w) = 1`. `scripts/bakeoff.py` runs both plus `uniform` on seeds 200-201 and applies the selection rule.

**Tech Stack:** Python 3.11, NumPy, SciPy `linprog` (HiGHS), PyTorch, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-02-superquantile-fallback-design.md`

## Global Constraints

- Branch `superquantile-fallback` (cut from `main`). Do not merge the `step-ladder` branch.
- `lam = 1.0`, `tail_frac = 0.25`, `se_cut = 1.0` keep their `RunConfig` defaults; no new config fields.
- Arms `fedavg`, `uniform`, `referee`, `referee_trainers_only` must behave exactly as before: the existing 228 tests pass unchanged, except parametrize lists that this plan extends.
- Bake-off seeds are 200 and 201 only; nothing in this plan runs seeds 100-104 or 0-9.
- Bake-off run settings, verbatim from the pilot's frozen config: `n_trainers=4`, `n_infer_only=4`, `rounds=30`, `lr=1e-4`, `score_batch=256`, `infer_quant="4bit"`; everything else `RunConfig` defaults.
- Selection rule, verbatim: B (`superquantile_referee`) is chosen only if its worst-device loss is strictly lower than A's (`superquantile`) on both seeds; in every other case A.
- Measure: `pilot.worst_loss_of(run_dir)` (worst-device test loss, mean of the last 3 rounds).
- Run tests with `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pytest -q`.

## Review Focus

1. **Two trainers with exactly equal loss at the tail boundary:** weights must be deterministic (lower proposal index ranks first), not depend on sort internals. Test in Task 1.
2. **A proposer whose score row is absent or whose monitor loss is NaN:** it keeps its even share, is never in the tail, and the weights still sum to 1. Test in Task 1.
3. **A single proposer (the others dropped as non-finite):** both arms give `w = [1.0]`. Tests in Tasks 1 and 2.
4. **Every referee absent in a round under `superquantile_referee`:** even weights and a note, not a zero update. Test in Task 2.
5. **Bake-off fed a diverged run (non-finite worst loss) or a run directory made with other settings:** it stops with a message naming the run; it never prints a choice. Test in Task 4.

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `referee/config.py` | modify | arm names; which arms solve the linear program; which force a full step |
| `referee/mix.py` | modify | `superquantile_weights`; `full_step` option of `solve_mix` |
| `referee/arms.py` | modify | the two new branches of `aggregate` |
| `referee/audit.py` | modify | leave-one-out and replay for the new arms |
| `referee/engine.py` | modify | use the config helper instead of a hard-coded arm tuple |
| `scripts/bakeoff.py` | create | run six dev runs, table, selection rule, `summary.json` |
| `tests/test_superquantile.py` | create | weights, both arms, replay, engine runs |
| `tests/test_bakeoff.py` | create | selection rule and script guards |
| `tests/test_flower_parity.py` | modify | add both arms to the arm parametrize list |
| `README.md`, `docs/midway/notes.md` | modify | how to run the bake-off; its result |

---

### Task 1: Arm `superquantile` (candidate A)

**Files:**
- Modify: `referee/config.py`, `referee/mix.py`, `referee/arms.py`
- Test: `tests/test_superquantile.py` (create)

**Interfaces:**
- Produces: `referee.config.ARMS` gains `"superquantile"`.
- Produces: `referee.mix.superquantile_weights(losses, tail_frac: float = 0.25, lam: float = 1.0) -> tuple[np.ndarray, str]`. `losses`: one entry per proposal (NaN or None = unknown). Returns `(w, note)`, `w` float64 of length K summing to 1; `note` is `""` or a reason.
- Produces: `aggregate("superquantile", ...)` returns the update `sum_k w_k * rescaled_delta_k` and a `MixResult` with that `w`, `predicted` all NaN, `objective` NaN, `used_rows` empty.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest
import torch

from referee.arms import aggregate
from referee.config import ARMS, RunConfig
from referee.mix import superquantile_weights
from referee.score import ScoreRow


def test_worst_trainer_gets_tail_plus_even_share():
    w, note = superquantile_weights([0.2, 0.9, 0.5, 0.4])
    np.testing.assert_allclose(w, [0.125, 0.625, 0.125, 0.125])
    assert note == ""

@pytest.mark.parametrize("losses,tail,expected", [
    ([1.0, 2.0], 0.25, [0.25, 0.75]),
    ([3.0, 2.0, 1.0], 0.5, [(2/3 + 1/3) / 2, (1/3 + 1/3) / 2, (0 + 1/3) / 2]),
    ([1, 2, 3, 4, 5, 6, 7, 8], 0.25, [0.0625] * 6 + [0.3125] * 2),
    ([0.7], 0.25, [1.0]),
])
def test_tail_is_taken_by_equal_mass_with_a_fractional_boundary(losses, tail, expected):
    w, _ = superquantile_weights(losses, tail_frac=tail)
    np.testing.assert_allclose(w, expected)
    assert abs(w.sum() - 1) < 1e-12

def test_equal_losses_rank_by_proposal_index():
    w, _ = superquantile_weights([0.5, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(w, [0.625, 0.125, 0.125, 0.125])

def test_unknown_loss_keeps_even_share_only():
    w, note = superquantile_weights([np.nan, 0.9, None, 0.4])
    np.testing.assert_allclose(w, [0.125, 0.625, 0.125, 0.125])
    w, note = superquantile_weights([np.nan, None])
    np.testing.assert_allclose(w, [0.5, 0.5])
    assert "even weights" in note

def _row(monitor, k=2):
    return ScoreRow(0.0, np.zeros(k), np.zeros(k), monitor_loss=monitor)

def test_arm_uses_each_proposers_own_monitor_loss():
    assert "superquantile" in ARMS
    cfg = RunConfig(name="t", seed=200, arm="superquantile", n_trainers=2, n_infer_only=2)
    # proposals come from devices 1 and 0 (owner order), device 1 is worse off;
    # the inference-only rows (2, 3) have the highest loss and must be ignored
    rows = [_row(0.3), _row(0.8), _row(9.0), _row(9.0)]
    d = [torch.ones(3), 3 * torch.ones(3)]
    upd, r = aggregate("superquantile", d, [1, 1], rows, np.zeros(4), 2, cfg, owner=[1, 0])
    np.testing.assert_allclose(r.w, [0.75, 0.25])
    assert torch.allclose(upd, torch.full((3,), 2.0))        # both rescaled to norm of median
    assert r.note.startswith("superquantile")

def test_arm_with_absent_proposer_row_and_single_proposal():
    cfg = RunConfig(name="t", seed=200, arm="superquantile", n_trainers=2, n_infer_only=2)
    d = [torch.ones(3), torch.ones(3)]
    _, r = aggregate("superquantile", d, [1, 1], [None, _row(0.8), None, None], np.zeros(4), 2, cfg,
                     owner=[0, 1])
    np.testing.assert_allclose(r.w, [0.25, 0.75])
    _, r = aggregate("superquantile", d[:1], [1], [_row(0.8, 1)] * 4, np.zeros(4), 2, cfg, owner=[0])
    np.testing.assert_allclose(r.w, [1.0])
```

- [ ] **Step 2: Run them to see them fail**

Run: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_superquantile.py`
Expected: import error, `superquantile_weights` not defined.

- [ ] **Step 3: Implement `superquantile_weights` in `referee/mix.py`**

Algorithm (the tests do not fully pin it):

```
known = indices with a finite loss, ordered by loss descending, ties by index ascending
m = len(known); if m == 0: return even weights, "no finite trainer loss; even weights"
tail = zeros(K); left = tail_frac
for i in known: take = min(1/m, left); tail[i] = take / tail_frac; left -= take; stop when left <= 0
w = (tail + lam * full(K, 1/K)) / (1 + lam)
```

- [ ] **Step 4: Add `"superquantile"` to `ARMS` in `referee/config.py` and the branch in `referee/arms.py`**

In `aggregate`: `mixed = rescale_to_median(deltas)`; `losses[k] = rows[owner[k]].monitor_loss` (NaN when the row is `None`; when `owner` is `None`, proposal k belongs to device k); weights from `superquantile_weights(losses, cfg.tail_frac, cfg.lam)`; result via `_placeholder(w, len(rows), "superquantile" + ("; " + note if note else ""))`.

- [ ] **Step 5: Run the new tests and the whole suite**

Run: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pytest -q`
Expected: all pass (228 + the new ones).

- [ ] **Step 6: Commit**

```bash
git add referee/config.py referee/mix.py referee/arms.py tests/test_superquantile.py
git commit -m "feat: superquantile arm weighted by trainers' own loss"
```

---

### Task 2: Arm `superquantile_referee` (candidate B)

**Files:**
- Modify: `referee/config.py`, `referee/mix.py`, `referee/arms.py`, `referee/audit.py`, `referee/engine.py`
- Test: `tests/test_superquantile.py`

**Interfaces:**
- Produces: `ARMS` gains `"superquantile_referee"`.
- Produces: `referee.config.LP_ARMS = ("referee", "referee_trainers_only", "superquantile_referee")` and `referee.config.full_step(arm: str) -> bool` (True only for `"superquantile_referee"`).
- Produces: `solve_mix(..., owners=None, full_step: bool = False)`. With `full_step=True` the program has `sum(w) = 1`; when no row is present or the solver fails, `w` is `1/K` each and the note ends with `"even weights"`.
- Produces: `leave_one_out` passes `full_step=full_step(cfg.arm)` to `solve_mix`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_superquantile.py`)

```python
from referee.audit import leave_one_out
from referee.config import LP_ARMS, full_step
from referee.mix import solve_mix


def test_full_step_picks_the_least_harmful_mix_instead_of_no_update():
    # every proposal hurts the worst-off device (row 3); P1 hurts it least
    gains = np.array([[0.2, 0.1], [0.2, 0.1], [0.2, 0.1], [-0.5, -0.1]])
    se = np.zeros((4, 2)); excess = np.array([0.0, 0.0, 0.0, 1.0])
    assert solve_mix(excess, gains, se).w.sum() < 1e-9
    r = solve_mix(excess, gains, se, full_step=True)
    assert abs(r.w.sum() - 1) < 1e-9 and r.w[1] > 0.99

def test_full_step_equals_referee_when_referee_already_uses_the_full_step():
    gains = np.array([[0.3, 0.1], [0.2, 0.4], [0.3, 0.2]])
    se = np.zeros((3, 2)); excess = np.zeros(3)
    a = solve_mix(excess, gains, se)
    assert abs(a.w.sum() - 1) < 1e-9
    np.testing.assert_allclose(solve_mix(excess, gains, se, full_step=True).w, a.w, atol=1e-7)

def test_full_step_with_no_referee_present_uses_even_weights():
    r = solve_mix(np.zeros(3), np.zeros((3, 2)), np.zeros((3, 2)), present=np.zeros(3, bool),
                  full_step=True)
    np.testing.assert_allclose(r.w, [0.5, 0.5])
    assert "even weights" in r.note
    # the plain referee program keeps its zero update
    assert solve_mix(np.zeros(3), np.zeros((3, 2)), np.zeros((3, 2)),
                     present=np.zeros(3, bool)).w.sum() == 0

def test_arm_superquantile_referee_reads_every_device_row():
    assert "superquantile_referee" in ARMS and "superquantile_referee" in LP_ARMS
    assert full_step("superquantile_referee") and not full_step("referee")
    cfg = RunConfig(name="t", seed=200, arm="superquantile_referee", n_trainers=2, n_infer_only=2)
    rows = [ScoreRow(0, np.array([0.0, 0.1]), np.zeros(2)), ScoreRow(0, np.array([0.1, 0.0]), np.zeros(2)),
            ScoreRow(0, np.array([-0.5, -0.1]), np.zeros(2)), ScoreRow(0, np.array([-0.5, -0.1]), np.zeros(2))]
    d = [torch.ones(3), torch.ones(3)]
    upd, r = aggregate("superquantile_referee", d, [1, 1], rows, np.array([0, 0, 1.0, 1.0]), 2, cfg,
                       owner=[0, 1])
    assert abs(r.w.sum() - 1) < 1e-9 and r.w[1] > 0.99
    assert torch.allclose(upd, torch.ones(3), atol=1e-6)
    _, one = aggregate("superquantile_referee", d[:1], [1],
                       [ScoreRow(0, np.array([-1.0]), np.zeros(1))] * 4, np.zeros(4), 2, cfg, owner=[0])
    np.testing.assert_allclose(one.w, [1.0], atol=1e-9)

def test_leave_one_out_uses_the_full_step_for_this_arm():
    cfg = RunConfig(name="t", seed=200, arm="superquantile_referee", n_trainers=2, n_infer_only=2)
    gains = np.array([[0.2, 0.1], [0.2, 0.1], [0.2, 0.1], [-0.5, -0.1]])
    loo = leave_one_out(np.array([0, 0, 0, 1.0]), gains, np.zeros((4, 2)), cfg)
    assert loo[3] > 0.5          # without device 3 the mix moves to P0
```

- [ ] **Step 2: Run them to see them fail**

Run: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_superquantile.py`
Expected: FAIL, `full_step` unknown.

- [ ] **Step 3: Implement**

- `referee/config.py`: extend `ARMS`; add `LP_ARMS` and `full_step`. `rows_for_arm` already returns every row for the new arm.
- `referee/mix.py` `solve_mix`: with `full_step`, pass the constraint `sum(w) = 1` to `linprog` as `A_eq`/`b_eq` (keep the `<= 1` row; it is then redundant), renormalise the clipped `w` to sum exactly 1, and return even weights with a note on the two early exits ("no referees present", solver failure). `objective` is NaN on those exits.
- `referee/arms.py`: the LP branch handles every arm in `LP_ARMS` and passes `full_step=full_step(arm)` through `_referee_mix`.
- `referee/audit.py` `leave_one_out`: add `full_step=full_step(cfg.arm)` to the keyword arguments.
- `referee/engine.py:400`: replace the tuple `("referee", "referee_trainers_only")` with `LP_ARMS`.

- [ ] **Step 4: Run the whole suite**

Run: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add referee tests/test_superquantile.py
git commit -m "feat: superquantile_referee arm (referee program with a forced full step)"
```

---

### Task 3: Replay, full runs and the Flower app

**Files:**
- Modify: `referee/audit.py`, `tests/test_flower_parity.py:64`, `tests/test_engine.py:37`
- Test: `tests/test_superquantile.py`

**Interfaces:**
- Consumes: `superquantile_weights`, `full_step`, `LP_ARMS` (Tasks 1-2).
- Produces: `recompute_w(record, cfg)` works for `superquantile_referee` (same as `referee`, with the full step) and for `superquantile` (from the record's `monitor_loss` and `owner`); other non-LP arms still raise `ValueError`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_superquantile.py`)

```python
from referee.audit import read_audit, recompute_w
from referee.engine import run


@pytest.mark.parametrize("arm", ["superquantile", "superquantile_referee"])
def test_run_applies_an_update_every_round_and_replays(tmp_path, tiny_factory, arm):
    cfg = RunConfig(name=arm, seed=200, rounds=4, arm=arm, lr=1e-2, infer_quant="fp32",
                    out_dir=str(tmp_path))
    recs = read_audit(run(cfg, base_factory=tiny_factory) / "audit.jsonl")
    assert len(recs) == 4
    for rec in recs:
        assert rec["no_update"] is False
        assert abs(sum(rec["w"]) - 1) < 1e-6
        np.testing.assert_allclose(recompute_w(rec, cfg), rec["w"], atol=1e-6)
        assert np.asarray(rec["gains"]).shape == (cfg.n_devices, cfg.n_trainers)

def test_replay_still_refuses_arms_without_a_rule():
    with pytest.raises(ValueError):
        recompute_w({"excess": [0.0], "gains": [[0.0]], "se": [[0.0]]},
                    RunConfig(name="t", seed=200, arm="uniform"))
```

Also add `"superquantile"` and `"superquantile_referee"` to the arm lists of `test_every_arm_runs` (`tests/test_engine.py:37`) and of the parity test (`tests/test_flower_parity.py:64`).

- [ ] **Step 2: Run them to see what fails**

Run: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_superquantile.py tests/test_engine.py tests/test_flower_parity.py`
Expected: the replay assertions fail (`cannot replay arm`). If a parity case fails, the Flower strategy has its own arm branch: fix it there so the Flower app and the engine agree.

- [ ] **Step 3: Implement `recompute_w` for the two arms in `referee/audit.py`**

- [ ] **Step 4: Run the whole suite**

Run: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add referee/audit.py tests
git commit -m "feat: audit replay and Flower parity for the superquantile arms"
```

---

### Task 4: Bake-off script

**Files:**
- Create: `scripts/bakeoff.py`
- Test: `tests/test_bakeoff.py` (create)

**Interfaces:**
- Consumes: `pilot.run_is_complete`, `pilot.worst_loss_of`, `pilot.cfg_dict`, `pilot.diff_keys`, `pilot.resolve_out_dir` (load `scripts/pilot.py` the way `scripts/stall_check.py` does); `referee.engine.run`; `referee.seeds.DEV`.
- Produces: `ARMS = ("superquantile", "superquantile_referee", "uniform")`.
- Produces: `bakeoff_config(seed: int, arm: str, out_dir) -> RunConfig`, name `f"bakeoff/{arm}_s{seed}"`, settings from Global Constraints.
- Produces: `choose(worst: dict[str, list[float]]) -> dict` with keys `chosen` (`"superquantile"` or `"superquantile_referee"`), `b_lower_on` (int), `worse_than_uniform_on_both` (bool); raises `SystemExit` naming the arm and seed position when a value is not finite.
- Produces: `main(argv=None, base_factory=None) -> dict` (the summary). Flags: `--seeds` (default `200,201`, dev seeds only), `--out-dir` (default `runs`). Runs what is missing, skips complete runs, refuses a run directory whose `config.json` differs, prints the table and the choice, writes `<out-dir>/bakeoff/summary.json` with `seeds`, `worst`, `choice` and the run settings.

- [ ] **Step 1: Write the failing tests**

```python
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_bakeoff", ROOT / "scripts" / "bakeoff.py")
bakeoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bakeoff)


def test_config_matches_the_pilots_frozen_settings():
    c = bakeoff.bakeoff_config(200, "superquantile", "runs")
    assert (c.name, c.n_trainers, c.n_infer_only, c.rounds, c.lr, c.score_batch, c.infer_quant) == \
        ("bakeoff/superquantile_s200", 4, 4, 30, 1e-4, 256, "4bit")
    assert (c.lam, c.tail_frac, c.se_cut) == (1.0, 0.25, 1.0)

@pytest.mark.parametrize("a,b,u,chosen,n,warn", [
    ([0.50, 0.50], [0.40, 0.45], [0.60, 0.60], "superquantile_referee", 2, False),
    ([0.50, 0.50], [0.40, 0.55], [0.60, 0.60], "superquantile", 1, False),     # split -> A
    ([0.50, 0.50], [0.50, 0.40], [0.60, 0.60], "superquantile", 1, False),     # tie on one -> A
    ([0.50, 0.50], [0.40, 0.45], [0.30, 0.30], "superquantile_referee", 2, True),
    ([0.50, 0.50], [0.60, 0.60], [0.45, 0.55], "superquantile", 0, False),
])
def test_selection_rule(a, b, u, chosen, n, warn):
    out = bakeoff.choose({"superquantile": a, "superquantile_referee": b, "uniform": u})
    assert (out["chosen"], out["b_lower_on"], out["worse_than_uniform_on_both"]) == (chosen, n, warn)

def test_non_finite_loss_is_refused():
    with pytest.raises(SystemExit, match="superquantile_referee"):
        bakeoff.choose({"superquantile": [0.5, 0.5], "superquantile_referee": [0.4, float("nan")],
                        "uniform": [0.6, 0.6]})

def _fake_run(out, seed, arm, loss, **change):
    cfg = bakeoff.bakeoff_config(seed, arm, out)
    d = Path(cfg.out_dir) / cfg.name
    d.mkdir(parents=True)
    conf = json.loads(json.dumps(cfg.__dict__)); conf.update(change)
    (d / "config.json").write_text(json.dumps(conf))
    (d / "metrics.jsonl").write_text("\n".join(
        json.dumps({"round": r, "test_loss": [loss, loss / 2], "test_acc": [0.5, 0.5]})
        for r in range(cfg.rounds + 1)))

def test_main_summarises_finished_runs_without_running(tmp_path, monkeypatch, capsys):
    import referee.engine as engine
    monkeypatch.setattr(engine, "run", lambda *a, **k: pytest.fail("must not run"))
    for s in (200, 201):
        for arm, loss in (("superquantile", 0.5), ("superquantile_referee", 0.4), ("uniform", 0.6)):
            _fake_run(tmp_path, s, arm, loss)
    out = bakeoff.main(["--out-dir", str(tmp_path)])
    assert out["choice"]["chosen"] == "superquantile_referee"
    assert out["worst"]["superquantile"] == [0.5, 0.5]
    assert json.loads((tmp_path / "bakeoff" / "summary.json").read_text())["choice"] == out["choice"]
    assert "chosen: superquantile_referee" in capsys.readouterr().out

def test_main_refuses_other_seeds_and_changed_settings(tmp_path):
    with pytest.raises(SystemExit, match="dev seeds"):
        bakeoff.main(["--seeds", "100", "--out-dir", str(tmp_path)])
    _fake_run(tmp_path, 200, "superquantile", 0.5, lr=5e-4)
    with pytest.raises(SystemExit, match="differs"):
        bakeoff.main(["--out-dir", str(tmp_path)])
```

- [ ] **Step 2: Run them to see them fail**

Run: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_bakeoff.py`
Expected: FAIL, `scripts/bakeoff.py` not found.

- [ ] **Step 3: Write `scripts/bakeoff.py`**

Follow the structure of `scripts/stall_check.py` (same `pilot` loading, same skip and config-diff checks). Import `run` inside `main` as `from referee.engine import run` after the guards, so the test's monkeypatch applies. Printed lines, exact text: a table header `arm seed worst-device loss`, then `B lower than A on N of M seeds`, then `chosen: <arm>`, and when `worse_than_uniform_on_both` is true a line starting `WARNING: the chosen arm is worse than uniform on both seeds`.

- [ ] **Step 4: Run the whole suite**

Run: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/bakeoff.py tests/test_bakeoff.py
git commit -m "feat: dev-seed bake-off between the two superquantile arms"
```

---

### Task 5: Run the bake-off and record it

**Files:**
- Modify: `README.md` (one short section: what the bake-off is and the command), `docs/midway/notes.md`

- [ ] **Step 1: Run it** (six 8-node runs on the GPU; restartable with the same command)

```bash
mkdir -p runs && HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/bakeoff.py 2>&1 | tee runs/bakeoff.log
```

Expected: the table, `B lower than A on N of 2 seeds`, `chosen: <arm>`, and `runs/bakeoff/summary.json`.

- [ ] **Step 2: Check the runs are sound.** In each of the four superquantile runs' `audit.jsonl`, every round has `no_update` false and weights summing to 1. Report the wall time of one run.

- [ ] **Step 3: Record the result.** Add a section "Bake-off: superquantile fallback" to `docs/midway/notes.md` with the command, the table, the choice, the wall time and the warning line if it was printed. Copy `runs/bakeoff/summary.json` to `docs/midway/bakeoff_summary.json`. Add the README section.

- [ ] **Step 4: Commit**

```bash
git add README.md docs/midway/notes.md docs/midway/bakeoff_summary.json
git commit -m "docs: bake-off result and the chosen fallback arm"
```

- [ ] **Step 5: Stop and report.** Tell the team the chosen arm and whether the warning was printed. The 10-seed main experiment is a separate plan.
