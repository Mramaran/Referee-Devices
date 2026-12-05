# Extra Arms Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the arms `vote_referee`, `fedmgda` and `fedprox`, the `sb64` run setting, and a script that runs them on seeds 0-9 and reports them beside the published 50 runs.

**Architecture:** Two pure weight functions in `referee/mix.py` and three branches in `referee/arms.py`; one optional argument in local training; a new run script that imports the helpers of `scripts/pilot.py` and `scripts/main_experiment.py`. A golden test recorded from commit `8fb6017` pins the six existing arms before any code changes.

**Tech Stack:** Python 3.11, PyTorch, NumPy, SciPy, pytest. Run tests with `.venv/bin/python -m pytest`.

**Spec:** `docs/superpowers/specs/2026-12-03-extra-arms-design.md`. Read it before any task.

## Global Constraints

- No existing arm may compute anything different. `tests/test_golden.py` (Task 1) must pass after every task.
- The existing test suite passes with no edits to existing test functions. New tests are added to the files, never by changing old ones.
- Do not edit `referee/flower_app/`, `scripts/main_experiment.py`, `scripts/plot_main.py`.
- Never run main seeds 0-9 or pilot seeds 100-104 while building. Tests use the tiny CPU factory (`tests/conftest.py`) or fake run folders.
- Fixed settings: 4 trainers + 4 inference-only, 30 rounds, lr 1e-4, score_batch 256, 4-bit referees, lam 1, tail_frac 0.25, se_cut 1.
- Published commit: `8fb60172de26f6961cc1d30bd8ab4cc237426fea`. FedProx grid: `(0.01, 0.1, 1.0)`. Dev seeds `(200, 201)`. Canary seeds: 0 and 5.
- New arm names exactly: `vote_referee`, `fedmgda`, `fedprox`. Run labels exactly: `sb64`, `vote_referee`, `fedmgda`, `fedprox`.
- Commit after every task with the repo's message style (`feat: ...`, `test: ...`, `docs: ...`).

## Review Focus

Inputs the spec implies that are most likely to bite; each has a test in the task named.

1. A round with fewer than 4 proposals (one dropped as non-finite), so proposal index ≠ device index. `vote_referee` and `fedmgda` must use `owner`, and work with K = 3. (Tasks 4, 5)
2. No usable referee row at all (every row absent or non-finite). `vote_referee` has zero voters everywhere and must give even weights with `forced` true. (Task 4)
3. Two identical proposals, so the Gram matrix is singular. `fedmgda` must still return valid weights. (Task 5)
4. `docs/midway/fedprox_mu.json` malformed, or holding a `mu` outside the grid. The run must refuse before any GPU time. (Task 7)
5. The teammate's machine holds `runs/main/` for seeds 0-4 only. `--seeds 0,1,2,3,4` must not demand seeds 5-9, and `--seeds 1,2` (no canary seed) must run without a canary. (Task 8)

---

### Task 1: Golden fixture for the six existing arms

**Files:**
- Create: `tests/golden/__init__.py` (empty), `tests/golden/trace.py`, `tests/golden/record.py`, `tests/golden/arms_8fb6017.json`
- Test: `tests/test_golden.py`

**Interfaces:**
- Produces: `tests.golden.trace.trace(arm: str, out_dir, factory) -> dict` with keys `"b"` (list over rounds of the flat B as a list of floats), `"w"` (list over rounds of the logged weights), `"test_loss"` (list over rounds 0..R of per-device lists). `GOLDEN_ARMS = ("fedavg", "uniform", "referee", "referee_trainers_only", "superquantile", "superquantile_referee")`.

- [ ] **Step 1: Write `tests/golden/trace.py`**

`trace` must use only names that exist at `8fb6017`: `engine.begin_run`, `engine._setup`, `engine.monitor_reference`, `engine.run_round`, `engine._test_batches`, `engine._evaluate`, `audit.AuditLog`, `audit.read_audit`, `model.get_b`. It repeats the loop of `engine.run` and keeps B after each round. Config, fixed:

```python
RunConfig(name=f"golden_{arm}", seed=7, arm=arm, n_trainers=4, n_infer_only=4, rounds=3,
          lr=1e-2, score_batch=64, infer_quant="fp32", out_dir=str(out_dir))
```

Call `torch.set_num_threads(1)` first.

- [ ] **Step 2: Write `tests/golden/record.py`**

`python tests/golden/record.py --out <path>`: builds `TinyFactory` from `tests/conftest.py` of the current working directory, runs `trace` for each of `GOLDEN_ARMS` in a temp dir, and writes JSON `{"commit": <git rev-parse HEAD>, "torch": torch.__version__, "platform": platform.platform(), "arms": {arm: trace}}`.

- [ ] **Step 3: Record the fixture from the published commit**

```bash
git worktree add /tmp/perceptron_8fb6017 8fb6017
cp -r tests/golden /tmp/perceptron_8fb6017/tests/
(cd /tmp/perceptron_8fb6017 && "$OLDPWD/.venv/bin/python" tests/golden/record.py --out "$OLDPWD/tests/golden/arms_8fb6017.json")
git worktree remove --force /tmp/perceptron_8fb6017
```

Expected: the JSON's `commit` starts with `8fb6017`.

- [ ] **Step 4: Write the test**

```python
@pytest.mark.parametrize("arm", GOLDEN_ARMS)
def test_existing_arm_matches_8fb6017(tmp_path, tiny_factory, arm):
    gold = json.loads(FIXTURE.read_text())
    got = trace(arm, tmp_path, tiny_factory)
    same_env = gold["torch"] == torch.__version__ and gold["platform"] == platform.platform()
    for key in ("b", "w", "test_loss"):
        if same_env:
            assert got[key] == gold["arms"][arm][key]
        else:
            np.testing.assert_allclose(got[key], gold["arms"][arm][key], rtol=0, atol=1e-6)
    if not same_env:
        warnings.warn("golden fixture recorded on another torch/platform; compared at 1e-6")

def test_fixture_was_recorded_at_the_published_commit():
    assert json.loads(FIXTURE.read_text())["commit"].startswith("8fb6017")
```

- [ ] **Step 5: Run it**

Run: `.venv/bin/python -m pytest tests/test_golden.py -v`
Expected: 7 passed (the code is still identical to `8fb6017`).

- [ ] **Step 6: Commit** `test: golden fixture of the six existing arms at 8fb6017`

---

### Task 2: Config: new arm names and `mu`

**Files:**
- Modify: `referee/config.py`, `scripts/pilot.py` (`diff_keys`)
- Test: `tests/test_config.py`, `tests/test_pilot.py`

**Interfaces:**
- Produces: `ARMS` with `"vote_referee", "fedmgda", "fedprox"` appended (order of the first six unchanged); `LP_ARMS` unchanged; `RunConfig.mu: float = 0.0` (declared after `out_dir`); `RunConfig.as_dict() -> dict` (all fields, without `mu` when `mu == 0`); `RunConfig.to_json` writes `as_dict()`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_config.py`)

```python
def test_new_arm_names():
    assert ARMS[:6] == ("fedavg", "uniform", "referee", "referee_trainers_only", "superquantile",
                        "superquantile_referee")
    assert ARMS[6:] == ("vote_referee", "fedmgda", "fedprox")
    assert LP_ARMS == ("referee", "referee_trainers_only", "superquantile_referee")

def test_mu_only_with_fedprox():
    with pytest.raises(ValueError, match="mu"):
        RunConfig(name="t", seed=0, arm="fedavg", mu=0.1)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="mu"):
            RunConfig(name="t", seed=0, arm="fedprox", mu=bad)
    assert RunConfig(name="t", seed=0, arm="fedprox", mu=0.1).mu == 0.1

def test_config_json_omits_mu_when_zero(tmp_path):
    RunConfig(name="t", seed=0).to_json(tmp_path / "a.json")
    RunConfig(name="t", seed=0, arm="fedprox", mu=0.1).to_json(tmp_path / "b.json")
    assert "mu" not in json.loads((tmp_path / "a.json").read_text())
    assert json.loads((tmp_path / "b.json").read_text())["mu"] == 0.1
    assert RunConfig.from_json(tmp_path / "a.json").mu == 0.0
    assert RunConfig.from_json(tmp_path / "b.json").mu == 0.1
```

Append to `tests/test_pilot.py`:

```python
def test_diff_keys_treats_absent_mu_as_zero():
    assert pilot.diff_keys({"lr": 1}, {"lr": 1, "mu": 0.0}) == []
    assert pilot.diff_keys({"lr": 1, "mu": 0.0}, {"lr": 1}) == []
    assert pilot.diff_keys({"lr": 1}, {"lr": 1, "mu": 0.1}) == ["mu"]
    assert pilot.diff_keys({"lr": 1}, {"lr": 2}) == ["lr"]
```

(Use the name under which `tests/test_pilot.py` already loads the script.)

- [ ] **Step 2: Run to see them fail**

Run: `.venv/bin/python -m pytest tests/test_config.py tests/test_pilot.py -q`
Expected: the four new tests fail.

- [ ] **Step 3: Implement**

`diff_keys` gains a module constant `ABSENT_DEFAULTS = {"mu": 0.0}` used as the fallback of both `.get` calls.

- [ ] **Step 4: Run the whole suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass, including `tests/test_golden.py`.

- [ ] **Step 5: Commit** `feat: arm names vote_referee, fedmgda, fedprox and the mu setting`

---

### Task 3: Proximal term in local training

**Files:**
- Modify: `referee/propose.py` (`train_proposal`), `referee/engine.py` (`device_propose`)
- Test: `tests/test_propose.py`

**Interfaces:**
- Produces: `train_proposal(model, b_global, batches, steps, lr, label_ids, mu: float = 0.0) -> torch.Tensor`. `device_propose` passes `mu=cfg.mu`.

- [ ] **Step 1: Write the failing tests**

```python
def test_mu_zero_is_bit_identical(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model)
    batches = [make_batch(8, s) for s in range(5)]
    a = train_proposal(tiny_model, b0, batches, 5, 1e-2, label_ids)
    b = train_proposal(tiny_model, b0, batches, 5, 1e-2, label_ids, mu=0.0)
    assert torch.equal(a, b)

def test_mu_shortens_the_delta(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model)
    batches = [make_batch(8, s) for s in range(5)]
    norm = lambda mu: train_proposal(tiny_model, b0, batches, 5, 1e-2, label_ids, mu=mu).norm().item()
    assert norm(1e6) < norm(10.0) < norm(0.0)
    assert norm(1e6) < 0.5 * norm(0.0)

def test_mu_leaves_model_at_b_global_without_grads(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model)
    train_proposal(tiny_model, b0, [make_batch(8, 0)], 1, 1e-2, label_ids, mu=1.0)
    assert torch.equal(get_b(tiny_model), b0)
    assert all(p.grad is None for p in tiny_model.parameters())
```

(If a threshold in the second test does not hold on the tiny model, change the `mu` values, not the ordering assertion; report the change.)

- [ ] **Step 2: Run to see them fail** (`TypeError: unexpected keyword 'mu'`)

- [ ] **Step 3: Implement**

When `mu > 0`, the loss of each step is `label_loss(...).mean() + 0.5 * mu * sum(((p - p0) ** 2).sum())` over the trained `lora_B` parameters, where `p0` are detached clones taken right after `set_b(model, b_start)`. When `mu == 0` the existing statements run unchanged: no clone, no added term.

- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/test_propose.py tests/test_golden.py tests/test_flower_parity.py -q`; expected: all pass.

- [ ] **Step 5: Commit** `feat: optional proximal term in train_proposal`

---

### Task 4: `vote_referee`

**Files:**
- Modify: `referee/mix.py`, `referee/arms.py`, `referee/engine.py` (`server_mix`), `referee/audit.py` (`recompute_w`)
- Test: `tests/test_mix.py`, `tests/test_arms.py`, `tests/test_audit.py`, `tests/test_engine.py`

**Interfaces:**
- Produces:
  - `MixResult.extra: dict | None = None` (last field).
  - `mix.vote_weights(gains, se, se_cut: float = 1.0, present=None, owners=None) -> MixResult` with `extra = {"votes_yes": list[int], "voters": list[int], "accepted": list[bool], "forced": bool}`, `predicted` all NaN, `objective` NaN, `used_rows` = the voting-eligible row indices, `note` = `"vote"` or `"vote; none accepted; top-voted"`.
  - `server_mix` passes `**(mix.extra or {})` into `audit.write`.
  - `recompute_w(record, cfg)` handles `cfg.arm == "vote_referee"`.

- [ ] **Step 1: Write the failing tests for `vote_weights`** (in `tests/test_mix.py`)

Helper: `table(yes_counts, n=8, owners=(0,1,2,3))` builds `gains` (n × K) with `+1.0` in the first `yes_counts[k]` non-owner rows of column k and `-1.0` elsewhere, the owner entry 0, and `se` zeros.

```python
def test_vote_examples():
    r = vote_weights(*table([5, 2, 4, 1]), owners=[0, 1, 2, 3])
    assert r.w.tolist() == [0.5, 0, 0.5, 0] and r.extra["forced"] is False
    assert r.extra["votes_yes"] == [5, 2, 4, 1] and r.extra["voters"] == [7, 7, 7, 7]
    r = vote_weights(*table([3, 2, 3, 1]), owners=[0, 1, 2, 3])
    assert r.w.tolist() == [0.5, 0, 0.5, 0] and r.extra["forced"] is True
    assert "none accepted" in r.note

def test_vote_needs_strict_majority():
    g, s = table([3, 4], n=7, owners=(0, 1))          # 6 voters each
    r = vote_weights(g, s, owners=[0, 1])
    assert r.extra["accepted"] == [False, True] and r.w.tolist() == [0, 1]

def test_vote_uses_se_cut():
    g = np.array([[0.0, 0.0], [0.5, 0.5], [0.5, 0.5]]); s = np.array([[0, 0], [0.4, 0.6], [0.4, 0.6]])
    assert vote_weights(g, s, se_cut=1.0, owners=[0, -1]).extra["votes_yes"] == [2, 0]

def test_vote_skips_owner_absent_and_non_finite_rows():
    g, s = table([7, 7]); g[5, 0] = np.nan
    present = np.ones(8, bool); present[6] = False
    r = vote_weights(g, s, present=present, owners=[0, 1])
    assert r.extra["voters"] == [5, 5]     # 8 rows - owner - absent row 6 - non-finite row 5
    assert vote_weights(*table([7, 7]), owners=None).extra["voters"] == [8, 8]

def test_vote_harm_sentinel_votes_no():
    g, s = table([7, 7]); g[3, 0] = -1e3
    assert vote_weights(g, s, owners=[0, 1]).extra["votes_yes"][0] == 6

def test_vote_no_usable_rows_gives_even_weights():
    g = np.full((4, 3), np.nan)
    r = vote_weights(g, g.copy(), owners=[0, 1, 2])
    assert np.allclose(r.w, 1 / 3) and r.extra["forced"] and r.extra["voters"] == [0, 0, 0]

def test_vote_owner_is_device_index_not_proposal_index():
    g, s = table([7, 7, 7], owners=(0, 2, 3))          # device 1's proposal was dropped
    r = vote_weights(g, s, owners=[0, 2, 3])
    assert r.extra["voters"] == [7, 7, 7] and np.allclose(r.w, 1 / 3)
```

- [ ] **Step 2: Run to see them fail** (`ImportError: vote_weights`)

- [ ] **Step 3: Implement `vote_weights`**

A row is eligible when present and its whole `gains` and `se` row is finite. Yes when `gains - se_cut * se > 0`. Accepted when `2 * yes > voters`. Forced when nothing is accepted: weight shared by the proposals with the maximum yes count. `K == 0` returns empty weights with note `"no proposals"`.

- [ ] **Step 4: Add the arm branch and the audit pass-through; tests in `tests/test_arms.py` and `tests/test_audit.py`**

```python
def test_vote_referee_update_is_weighted_rescaled_deltas():
    d = [torch.ones(3), 3 * torch.ones(3)]
    rows = [ScoreRow(0, np.array([0.0, -1.0]), np.zeros(2)), ScoreRow(0, np.array([1.0, 0.0]), np.zeros(2)),
            ScoreRow(0, np.array([1.0, -1.0]), np.zeros(2)), ScoreRow(0, np.array([1.0, -1.0]), np.zeros(2))]
    upd, r = aggregate("vote_referee", d, [1, 1], rows, np.zeros(4), 2, RunConfig(name="t", seed=0, arm="vote_referee"), owner=[0, 1])
    assert r.w.tolist() == [1.0, 0.0]
    assert torch.allclose(upd, rescale_to_median(d)[0])
```

In `tests/test_audit.py`: for each of the six old arms, run 2 rounds on the tiny factory and assert the record's key set equals this exact set: `{"round", "w", "share", "no_update", "excess", "gains", "se", "predicted", "loo", "note", "proposer_norms", "present", "objective", "used_rows", "owner", "own_weight", "monitor_loss", "realised", "verify"}`.

In `tests/test_engine.py`:

```python
def test_vote_referee_tiny_run(tmp_path, tiny_factory):
    cfg = RunConfig(name="v", seed=100, rounds=3, arm="vote_referee", n_trainers=4, n_infer_only=4,
                    lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))
    d = run(cfg, tiny_factory)
    assert all(np.isfinite(json.loads(l)["test_loss"]).all() for l in open(d / "metrics.jsonl"))
    for rec in read_audit(d / "audit.jsonl"):
        assert abs(sum(rec["w"]) - 1) < 1e-12 and not rec["no_update"]
        assert {"votes_yes", "voters", "accepted", "forced"} <= set(rec)
        assert np.allclose(recompute_w(rec, cfg), rec["w"])
```

`recompute_w` for this arm calls `vote_weights` with the record's `gains`, `se`, `present`, `owner` and `cfg.se_cut` (JSON `null` → NaN).

- [ ] **Step 5: Run** `.venv/bin/python -m pytest -q`; expected: all pass, golden included.

- [ ] **Step 6: Commit** `feat: vote_referee arm (accept/reject-only referees)`

---

### Task 5: `fedmgda`

**Files:**
- Modify: `referee/mix.py`, `referee/arms.py`, `referee/audit.py`
- Test: `tests/test_mix.py`, `tests/test_arms.py`, `tests/test_engine.py`

**Interfaces:**
- Consumes: `MixResult.extra` (Task 4).
- Produces: `mix.min_norm_weights(gram) -> np.ndarray` (float64, length K, `>= 0`, sums to 1). The arm's `extra = {"gram": K×K list, "update_norm": float, "median_norm": float}`; note `"fedmgda"`. `recompute_w` handles `cfg.arm == "fedmgda"` by `min_norm_weights(record["gram"])`.

- [ ] **Step 1: Write the failing tests for `min_norm_weights`**

```python
def gram(*vs):
    v = np.array(vs, dtype=float); return v @ v.T

def test_opposite_and_orthogonal():
    assert np.allclose(min_norm_weights(gram([1, 0], [-1, 0])), [0.5, 0.5])
    assert np.allclose(min_norm_weights(gram([1, 0], [0, 1])), [0.5, 0.5])

def test_boundary_solution_has_an_exact_zero():
    w = min_norm_weights(gram([1, 0], [2, 0], [0, 1]))     # [2,0] never helps
    assert w[1] == 0.0 and np.allclose(w, [0.5, 0, 0.5])

def test_single_and_identical_proposals():
    assert min_norm_weights(gram([3, 4])).tolist() == [1.0]
    w = min_norm_weights(gram([1, 2], [1, 2], [1, 2]))     # singular Gram
    assert np.all(w >= 0) and abs(w.sum() - 1) < 1e-12

def test_zero_delta_gets_no_weight_unless_all_zero():
    assert np.allclose(min_norm_weights(gram([0, 0], [1, 0], [0, 1])), [0, 0.5, 0.5])
    assert np.allclose(min_norm_weights(gram([0, 0], [0, 0])), [0.5, 0.5])

@pytest.mark.parametrize("k,seed", [(3, 0), (3, 1), (4, 2), (4, 3), (4, 4)])
def test_matches_brute_force(k, seed):
    v = np.random.default_rng(seed).normal(size=(k, 6)); g = v @ v.T
    w = min_norm_weights(g)
    grid = [np.array(c) / 40 for c in itertools.product(range(41), repeat=k) if sum(c) == 40]
    best = min(float(x @ g @ x) for x in grid)
    assert np.all(w >= 0) and abs(w.sum() - 1) < 1e-12
    assert w @ g @ w <= best + 1e-9
    assert np.array_equal(w, min_norm_weights(g))
```

- [ ] **Step 2: Run to see them fail**

- [ ] **Step 3: Implement `min_norm_weights`**

```python
def min_norm_weights(gram) -> np.ndarray:
    g = np.asarray(gram, dtype=np.float64)
    k = g.shape[0]
    live = [i for i in range(k) if g[i, i] > 0]
    if not live:
        return np.full(k, 1.0 / k)
    best_w, best_v = None, np.inf
    for size in range(1, len(live) + 1):
        for s in itertools.combinations(live, size):          # fixed order: by size, then lexicographic
            m = len(s)
            kkt = np.zeros((m + 1, m + 1))
            kkt[:m, :m] = 2 * g[np.ix_(s, s)]
            kkt[:m, m] = kkt[m, :m] = 1.0
            sol = np.linalg.lstsq(kkt, np.r_[np.zeros(m), 1.0], rcond=None)[0][:m]
            if (sol < -1e-12).any() or abs(sol.sum() - 1) > 1e-9:
                continue
            sol = np.clip(sol, 0.0, None); sol /= sol.sum()
            w = np.zeros(k); w[list(s)] = sol
            v = float(w @ g @ w)
            if v < best_v - 1e-15:
                best_w, best_v = w, v
    return best_w
```

(Singletons are always feasible, so `best_w` is never `None`.)

- [ ] **Step 4: Arm branch and tests**

The branch rescales with `rescale_to_median`, builds the Gram matrix from the rescaled deltas flattened in float64, takes `min_norm_weights`, and after the common update loop fills `extra["update_norm"]` (norm of the update) and `extra["median_norm"]` (norm of a non-zero rescaled delta; 0.0 if none).

```python
def test_fedmgda_update_uses_rescaled_deltas_and_is_not_renormalised():
    d = [torch.tensor([1.0, 0, 0]), torch.tensor([0, 3.0, 0])]
    cfg = RunConfig(name="t", seed=0, arm="fedmgda")
    upd, r = aggregate("fedmgda", d, [1, 1], [None] * 4, np.zeros(4), 2, cfg, owner=[0, 1])
    assert np.allclose(r.w, [0.5, 0.5]) and torch.allclose(upd, torch.tensor([1.0, 1.0, 0]))   # median norm 2
    assert np.isclose(r.extra["median_norm"], 2.0) and np.isclose(r.extra["update_norm"], 2 ** 0.5)

def test_fedmgda_never_longer_than_uniform_or_any_delta():
    g = torch.Generator().manual_seed(0); d = [torch.randn(50, generator=g) for _ in range(4)]
    cfg = RunConfig(name="t", seed=0, arm="fedmgda")
    upd, r = aggregate("fedmgda", d, [1] * 4, [None] * 8, np.zeros(8), 4, cfg)
    uni, _ = aggregate("uniform", d, [1] * 4, [None] * 8, np.zeros(8), 4, RunConfig(name="t", seed=0))
    assert upd.norm() <= uni.norm() + 1e-6 and upd.norm() <= r.extra["median_norm"] + 1e-6

def test_fedmgda_with_three_proposals():
    d = [torch.eye(3)[i] for i in range(3)]
    _, r = aggregate("fedmgda", d, [1] * 3, [None] * 8, np.zeros(8), 4, RunConfig(name="t", seed=0, arm="fedmgda"), owner=[0, 2, 3])
    assert np.allclose(r.w, 1 / 3)
```

Tiny engine run in `tests/test_engine.py`: as `test_vote_referee_tiny_run` with `arm="fedmgda"` and the key set `{"gram", "update_norm", "median_norm"}`.

- [ ] **Step 5: Run** `.venv/bin/python -m pytest -q`; expected: all pass.

- [ ] **Step 6: Commit** `feat: fedmgda arm (min-norm combination of trainer updates)`

---

### Task 6: `fedprox` arm and the small-scoring-batch run

**Files:**
- Modify: `referee/arms.py`
- Test: `tests/test_arms.py`, `tests/test_engine.py`

**Interfaces:**
- Consumes: `RunConfig.mu` (Task 2), `train_proposal(mu=)` via `device_propose` (Task 3), `MixResult.extra` (Task 4).
- Produces: `aggregate("fedprox", ...)` = the `fedavg` branch with note `"fedprox"` and `extra = {"mu": cfg.mu}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_fedprox_aggregates_exactly_like_fedavg():
    d = [torch.ones(3), 3 * torch.ones(3)]
    a, ra = aggregate("fedavg", d, [60, 40], [None] * 4, np.zeros(4), 2, RunConfig(name="t", seed=0))
    b, rb = aggregate("fedprox", d, [60, 40], [None] * 4, np.zeros(4), 2, RunConfig(name="t", seed=0, arm="fedprox", mu=0.1))
    assert torch.equal(a, b) and np.array_equal(ra.w, rb.w) and rb.extra == {"mu": 0.1} and ra.extra is None
```

`tests/test_engine.py`:

```python
def test_fedprox_tiny_run_differs_from_fedavg(tmp_path, tiny_factory):
    kw = dict(seed=100, rounds=3, n_trainers=4, n_infer_only=4, lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))
    a = run(RunConfig(name="a", arm="fedavg", **kw), tiny_factory)
    p = run(RunConfig(name="p", arm="fedprox", mu=10.0, **kw), tiny_factory)
    load = lambda d: [json.loads(l)["test_loss"] for l in open(d / "metrics.jsonl")]
    assert load(a)[0] == load(p)[0] and load(a)[-1] != load(p)[-1]
    recs = read_audit(p / "audit.jsonl")
    assert all(r["mu"] == 10.0 and abs(sum(r["w"]) - 1) < 1e-12 for r in recs)
    assert [r["w"] for r in recs] == [r["w"] for r in read_audit(a / "audit.jsonl")]

def test_b_with_small_scoring_batch_runs(tmp_path, tiny_factory):
    cfg = RunConfig(name="sb", seed=100, rounds=3, arm="superquantile_referee", n_trainers=4, n_infer_only=4,
                    lr=1e-2, score_batch=8, infer_quant="fp32", out_dir=str(tmp_path))
    d = run(cfg, tiny_factory)
    for rec in read_audit(d / "audit.jsonl"):
        assert abs(sum(rec["w"]) - 1) < 1e-9 and np.allclose(recompute_w(rec, cfg), rec["w"])
```

- [ ] **Step 2: Run to see the fedprox tests fail; the small-batch test should already pass**

- [ ] **Step 3: Implement the branch**

- [ ] **Step 4: Run** `.venv/bin/python -m pytest -q`; expected: all pass.

- [ ] **Step 5: Commit** `feat: fedprox arm`

---

### Task 7: `scripts/extra_experiment.py`: configs and the FedProx dev grid

**Files:**
- Create: `scripts/extra_experiment.py`
- Test: `tests/test_extra_experiment.py`

**Interfaces:**
- Produces (module-level, used by Tasks 8-10):
  - `PUBLISHED_HEAD = "8fb60172de26f6961cc1d30bd8ab4cc237426fea"`, `MU_GRID = (0.01, 0.1, 1.0)`, `DEV_SEEDS = (200, 201)`, `LABELS = ("sb64", "vote_referee", "fedmgda", "fedprox")`, `CANARY_ARMS = ("superquantile_referee", "fedavg")`, `CANARY_SEEDS = (0, 5)`, `MU_FILE = ROOT / "docs" / "midway" / "fedprox_mu.json"`.
  - `pilot`, `mx`: the two scripts loaded with `importlib` as `main_experiment.py` loads `pilot.py`.
  - `extra_config(label: str, seed: int, out_dir, mu: float | None = None) -> RunConfig`: name `extra/<label>_s<seed>`; `sb64` → arm B, `score_batch=64`; `fedprox` → `mu` required.
  - `canary_config(arm: str, seed: int, out_dir) -> RunConfig`: name `extra/canary_<arm>_s<seed>`, otherwise equal to `mx.main_config(seed, arm, out_dir)`.
  - `dev_config(mu: float, seed: int, out_dir) -> RunConfig`: name `extra_dev/fedprox_mu<mu>_s<seed>` (format `mu` with `%g`).
  - `choose_mu(worst: dict[float, list[float]]) -> float`.
  - `read_mu(path=MU_FILE) -> float`.
  - `run_dev_grid(out_dir, base_factory=None, git_checks=True) -> dict`.

- [ ] **Step 1: Write the failing tests**

```python
def test_configs():
    c = ex.extra_config("sb64", 3, "runs")
    assert (c.name, c.arm, c.score_batch, c.mu) == ("extra/sb64_s3", "superquantile_referee", 64, 0.0)
    for label in ("vote_referee", "fedmgda"):
        c = ex.extra_config(label, 3, "runs")
        assert (c.name, c.arm, c.score_batch) == (f"extra/{label}_s3", label, 256)
    c = ex.extra_config("fedprox", 3, "runs", mu=0.1)
    assert (c.arm, c.mu, c.score_batch) == ("fedprox", 0.1, 256)
    with pytest.raises(SystemExit, match="mu"):
        ex.extra_config("fedprox", 3, "runs")
    base = ex.pilot.cfg_dict(ex.mx.main_config(3, "fedavg", "runs"))
    can = ex.pilot.cfg_dict(ex.canary_config("fedavg", 3, "runs"))
    assert can.pop("name") == "extra/canary_fedavg_s3" and base.pop("name") and can == base
    d = ex.dev_config(0.01, 200, "runs")
    assert (d.name, d.arm, d.mu, d.seed) == ("extra_dev/fedprox_mu0.01_s200", "fedprox", 0.01, 200)
    # every new config equals the main config except in the declared keys
    for label, keys in (("sb64", ["name", "score_batch"]), ("vote_referee", ["arm", "name"]),
                        ("fedmgda", ["arm", "name"])):
        assert ex.pilot.diff_keys(ex.pilot.cfg_dict(ex.extra_config(label, 3, "runs")),
                                  ex.pilot.cfg_dict(ex.mx.main_config(3, "superquantile_referee", "runs"))) == keys

def test_choose_mu():
    assert ex.choose_mu({0.01: [0.5, 0.5], 0.1: [0.4, 0.5], 1.0: [0.6, 0.6]}) == 0.1
    assert ex.choose_mu({0.01: [0.4, 0.5], 0.1: [0.5, 0.4], 1.0: [0.6, 0.6]}) == 0.01   # tie -> smaller
    for bad in ({0.01: [0.5, 0.5], 0.1: [0.4, 0.5]},                     # a grid value missing
                {0.01: [0.5], 0.1: [0.4, 0.5], 1.0: [0.6, 0.6]},          # a seed missing
                {0.01: [0.5, float("nan")], 0.1: [0.4, 0.5], 1.0: [0.6, 0.6]}):
        with pytest.raises(SystemExit, match="refusing to choose"):
            ex.choose_mu(bad)

@pytest.mark.parametrize("text", ["", "{", '{"chosen_mu": 0.5}', '{"chosen_mu": "0.1"}', '{"mu": 0.1}'])
def test_read_mu_refuses_bad_files(tmp_path, text):
    p = tmp_path / "mu.json"; p.write_text(text)
    with pytest.raises(SystemExit, match="fedprox_mu|mu"):
        ex.read_mu(p)

def test_read_mu(tmp_path):
    p = tmp_path / "mu.json"; p.write_text('{"chosen_mu": 0.1}')
    assert ex.read_mu(p) == 0.1
    with pytest.raises(SystemExit, match="dev grid"):
        ex.read_mu(tmp_path / "missing.json")

def test_dev_grid_runs_six_and_writes_the_choice(tmp_path, monkeypatch):
    seen = []
    def fake_run(cfg, base_factory=None):       # worst loss = mu-dependent constant
        seen.append(cfg.name); _write_metrics(Path(cfg.out_dir) / cfg.name, cfg, {0.01: 0.5, 0.1: 0.3, 1.0: 0.6}[cfg.mu])
    monkeypatch.setattr("referee.engine.run", fake_run)
    out = ex.run_dev_grid(tmp_path, git_checks=False)
    assert len(seen) == 6 and out["chosen_mu"] == 0.1
    saved = json.loads((tmp_path / "extra_dev" / "summary.json").read_text())
    assert saved["chosen_mu"] == 0.1 and saved["grid"] == [0.01, 0.1, 1.0] and saved["seeds"] == [200, 201]
    seen.clear(); ex.run_dev_grid(tmp_path, git_checks=False); assert seen == []     # all skipped
```

`_write_metrics(d, cfg, loss)` is a test helper writing `config.json` (via `cfg.to_json`) and a 31-row `metrics.jsonl` with `test_loss = [loss] * 8`, `test_acc = [0.8] * 8`.

- [ ] **Step 2: Run to see them fail**

- [ ] **Step 3: Implement**

`run_dev_grid` follows `scripts/bakeoff.py::main`: refuse a folder whose `config.json` differs (`pilot.diff_keys`), skip complete runs, run the rest, then `choose_mu` and write `runs/extra_dev/summary.json` with keys `chosen_mu`, `grid`, `seeds`, `worst` (`{"0.01": [..], ...}`), `rule` (the spec's sentence), `head`, `settings`. With `git_checks` it first refuses a dirty tree using the guarded paths of Task 8.

- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/test_extra_experiment.py -q`; expected: pass.

- [ ] **Step 5: Commit** `feat: extra-experiment configs and the FedProx dev grid`

---

### Task 8: `scripts/extra_experiment.py`: main-seed runs, canary, refusals, redo

**Files:**
- Modify: `scripts/extra_experiment.py`
- Test: `tests/test_extra_experiment.py`

**Interfaces:**
- Consumes: Task 7.
- Produces:
  - `GUARDED_PATHS = ("referee", ":(exclude)referee/flower_app", "scripts/extra_experiment.py", "scripts/main_experiment.py", "scripts/pilot.py", "pyproject.toml", "requirements.lock.txt", "docs/midway/fedprox_mu.json")`.
  - `MACHINE_KEYS = ("hostname",) + tuple(pilot.HARDWARE_KEYS)`.
  - `machine_problems(seed: int, out_dir, now: dict) -> list[str]`: one message per reason seed's published runs (`runs/main/<arm>_s<seed>/` for the five `mx.ARMS`) are incomplete here or differ from `now` in a `MACHINE_KEYS` entry.
  - `plan_for(seeds: list[int], out_dir, mu: float) -> list[RunConfig]`: canaries first for each seed in `CANARY_SEEDS ∩ seeds`, then per seed the four labels in `LABELS` order.
  - `run_seeds(seeds, out_dir, base_factory=None, git_checks=True, mu_file=MU_FILE, now=None) -> None`.
  - `redo_arm(label: str, seeds, out_dir, old_head: str) -> list[Path]`: moves `runs/extra/<label>_s<seed>/` to `runs/extra_void/<label>_s<seed>__<old_head[:7]>/`.
  - `main(argv=None, base_factory=None, git_checks=True, mu_file=None)` with `--dev-grid`, `--seeds`, `--redo-arm LABEL`, `--summarize-only`, `--out-dir`.

- [ ] **Step 1: Write the failing tests**

Test helpers: `_published(out, seeds, hostname="H", gpu="RTX", head=ex.PUBLISHED_HEAD, split="h1")` writes the five published run folders per seed (config via `cfg.to_json`, 31 metrics rows, `data.json`, `provenance.json` with `head`, `dirty: ""`, `hostname`, `gpu` and the library keys); `NOW = {"hostname": "H", "gpu": "RTX", ...same library values}`; `fake_run` as in Task 7 that also writes `data.json`.

```python
def test_plan_order_and_canary():
    names = [c.name for c in ex.plan_for([5, 6], "runs", 0.1)]
    assert names[:2] == ["extra/canary_superquantile_referee_s5", "extra/canary_fedavg_s5"]
    assert names[2:6] == [f"extra/{l}_s5" for l in ex.LABELS] and len(names) == 10
    assert not any("canary" in c.name for c in ex.plan_for([6, 7], "runs", 0.1))      # Review Focus 5

@pytest.mark.parametrize("seeds,msg", [("200", "main seeds"), ("3,3", "twice"), ("", "no seeds")])
def test_refuses_bad_seeds(tmp_path, seeds, msg): ...          # via ex.main(["--seeds", seeds, ...], git_checks=False)

def test_refuses_without_mu_file(tmp_path):
    _published(tmp_path, [5])
    with pytest.raises(SystemExit, match="dev grid"):
        ex.run_seeds([5], tmp_path, git_checks=False, mu_file=tmp_path / "none.json", now=NOW)

def test_machine_check(tmp_path):
    _published(tmp_path, [0], hostname="NIRMAL"); _published(tmp_path, [5])
    assert ex.machine_problems(5, tmp_path, NOW) == []
    assert any("hostname" in m for m in ex.machine_problems(0, tmp_path, NOW))
    assert any("not complete" in m for m in ex.machine_problems(6, tmp_path, NOW))
    assert any("torch" in m for m in ex.machine_problems(5, tmp_path, {**NOW, "torch": "9.9"}))

def test_only_the_requested_seeds_need_published_runs(tmp_path, monkeypatch, mu_file):   # Review Focus 5
    _published(tmp_path, [1, 2]); monkeypatch.setattr("referee.engine.run", fake_run)
    ex.run_seeds([1, 2], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)
    assert len(list((tmp_path / "extra").iterdir())) == 8

def test_refuses_seed_from_another_machine_before_any_run(tmp_path, monkeypatch, mu_file):
    _published(tmp_path, [5]); _published(tmp_path, [0], hostname="NIRMAL")
    monkeypatch.setattr("referee.engine.run", lambda *a, **k: pytest.fail("must not run"))
    with pytest.raises(SystemExit, match="seed 0"):
        ex.run_seeds([5, 0], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)

def test_skips_complete_and_refuses_changed_config(tmp_path, monkeypatch, mu_file):
    # run once, run again -> no run called; then edit one config.json's lr -> SystemExit "differs"

def test_new_runs_get_provenance(tmp_path, monkeypatch, mu_file):
    # every runs/extra/*/provenance.json has head, dirty, hostname, gpu

def test_dirty_tree_is_refused():
    with pytest.raises(SystemExit, match="uncommitted"):
        ex.mx.check_clean_tree(" M referee/mix.py\n")
    assert "docs/midway/fedprox_mu.json" in ex.GUARDED_PATHS and "scripts/extra_experiment.py" in ex.GUARDED_PATHS

def test_redo_arm_moves_folders_and_keeps_them(tmp_path, monkeypatch, mu_file):
    # after a full fake run of seed 5: redo_arm("fedmgda", [5], tmp_path, "aaaaaaa1234") ->
    # runs/extra/fedmgda_s5 is gone, runs/extra_void/fedmgda_s5__aaaaaaa exists with its metrics;
    # a second redo with the same head raises SystemExit "already" (never overwrite a void folder);
    # redo_arm("canary", ...) and redo_arm("nope", ...) raise SystemExit "label"
```

Write the three sketched tests in full, in the style of the others.

- [ ] **Step 2: Run to see them fail**

- [ ] **Step 3: Implement**

Order inside `run_seeds`: seeds check → git clean check (`mx.check_clean_tree` on `git status --porcelain -- GUARDED_PATHS`, as `mx.git_info`) → `read_mu` → `machine_problems` for every seed (refuse listing all) → existing-config check for every planned run → then the runs, each with `provenance.json` written first (`pilot.collect_provenance`). `now` defaults to `pilot.collect_provenance(pilot.NO_GIT)`.

`--redo-arm LABEL` with `--seeds`: runs `pytest tests/test_golden.py -q` in a subprocess and refuses unless it exits 0; reads the old head from the arm's first `provenance.json`; refuses when that head equals the current head ("nothing changed"); calls `redo_arm`; then `run_seeds` (complete runs of other arms are skipped).

- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/test_extra_experiment.py -q`; expected: pass.

- [ ] **Step 5: Commit** `feat: extra-experiment main-seed runs, canary, refusals and per-arm redo`

---

### Task 9: `scripts/extra_experiment.py`: the summary

**Files:**
- Modify: `scripts/extra_experiment.py`
- Test: `tests/test_extra_experiment.py`

**Interfaces:**
- Consumes: Tasks 7-8; `metrics.paired_wins`, `metrics.bootstrap_ci`, `pilot.worst_loss_of`, `mx.mean_acc_of`, `pilot.DATA_KEYS`, `audit.read_audit`.
- Produces:
  - `canary_result(new_dir, old_dir) -> dict` with keys `identical: bool`, `max_abs_diff: float`, `worst_measure_diff: float` (new − old).
  - `summarize(out_dir, mu_file=MU_FILE) -> dict | None`, writing `runs/extra/summary.json`.

Summary keys: `seeds`, `labels`, `worst` and `accuracy` (per label, 10 values, `null` for a failed run), `published` (`{"superquantile_referee": [...], "fedavg": [...]}` worst values), `b_vs` (per label: `wins`, `n`, `mean_diff` = mean(arm − B), `ci_95`), `fedprox_vs_fedavg` (same four keys, wins = fedprox strictly lower), `accuracy_gap_vs_fedavg_points` (per label), `canary` (per `<arm>_s<seed>`), `forced_rounds` (per seed list and `total`, for `vote_referee`), `fedmgda_norm_ratio` (mean of `update_norm / median_norm` over all rounds and seeds), `failed_runs`, `voided_runs` (folder names under `runs/extra_void/`), `heads` (`{"published": ..., per label: ..., "canary": ...}`), `chosen_mu`, `dev_grid` (contents of the mu file), `notes` (the fixed wording of spec §7 as a list of strings), `provenance`.

- [ ] **Step 1: Write the failing tests**

Use fake folders: `_published(tmp, range(10))` with B worst 0.40 and fedavg 0.60 on every seed; `_extra(tmp, losses={"sb64": 0.45, "vote_referee": 0.50, "fedmgda": 0.35, "fedprox": 0.55})` writing all 40 runs plus 4 canaries at head `"new1"`, with audit lines carrying `forced` (true in 2 rounds per seed) for `vote_referee` and `update_norm=1.0, median_norm=2.0` for `fedmgda`.

```python
def test_summary_numbers(tmp_path, mu_file):
    s = ex.summarize(tmp_path, mu_file)
    assert s["b_vs"]["sb64"] == {"wins": 10, "n": 10, "mean_diff": pytest.approx(0.05), "ci_95": [pytest.approx(0.05)] * 2}
    assert s["b_vs"]["fedmgda"]["wins"] == 0 and s["b_vs"]["fedmgda"]["mean_diff"] == pytest.approx(-0.05)
    assert s["fedprox_vs_fedavg"]["wins"] == 10 and s["fedprox_vs_fedavg"]["mean_diff"] == pytest.approx(-0.05)
    assert s["forced_rounds"]["total"] == 20 and s["fedmgda_norm_ratio"] == pytest.approx(0.5)
    assert s["heads"]["published"] == ex.PUBLISHED_HEAD and s["heads"]["fedmgda"] == "new1"
    assert s["chosen_mu"] == 0.1 and s["failed_runs"] == [] and len(s["notes"]) >= 5
    assert json.loads((tmp_path / "extra" / "summary.json").read_text())["labels"] == list(ex.LABELS)

def test_canary_result(tmp_path):
    # identical metrics -> {"identical": True, "max_abs_diff": 0.0, "worst_measure_diff": 0.0}
    # one loss changed by 0.01 in the last round on the worst device -> identical False, max 0.01, worst diff 0.01/3

def test_missing_run_returns_none(tmp_path, mu_file): ...           # delete one folder -> None, message lists it

@pytest.mark.parametrize("break_it,msg", [
    ("published_head", "8fb6017"), ("two_heads_in_one_arm", "one commit"), ("dirty", "dirty"),
    ("data", "split_hashes"), ("hostname", "hostname"), ("missing_loss", "missing")])
def test_summary_refusals(tmp_path, mu_file, break_it, msg): ...     # each raises SystemExit(1) and prints msg

def test_arms_may_be_on_different_commits(tmp_path, mu_file):
    # rewrite the 10 fedmgda provenance heads to "new2" -> summarize succeeds, heads["fedmgda"] == "new2"

def test_non_finite_run_is_reported_as_failed_not_refused(tmp_path, mu_file):
    # put NaN in one round of vote_referee_s3 -> s["failed_runs"] == ["vote_referee_s3"],
    # s["worst"]["vote_referee"][3] is None, s["b_vs"]["vote_referee"]["n"] == 9

def test_void_folders_are_listed(tmp_path, mu_file): ...             # mkdir runs/extra_void/fedmgda_s5__aaaaaaa
```

Write every sketched test in full.

- [ ] **Step 2: Run to see them fail**

- [ ] **Step 3: Implement `canary_result` and `summarize`**

`summarize` prints the same kind of table as `mx.summarize` (per-seed worst loss for B, fedavg and the four labels; one line per comparison; accuracy line; canary lines; the notes). JSON is written with `allow_nan=False`.

- [ ] **Step 4: Run** `.venv/bin/python -m pytest -q`; expected: all pass.

- [ ] **Step 5: Commit** `feat: extra-experiment summary`

---

### Task 10: `scripts/plot_extra.py`

**Files:**
- Create: `scripts/plot_extra.py`
- Test: `tests/test_plot_extra.py`

**Interfaces:**
- Consumes: `runs/extra/summary.json` (Task 9) for worst losses; `audit.jsonl` `own_weight` of `runs/main/` (B, fedavg) and `runs/extra/` (four labels) for shares.
- Produces: `FIGURES = ("extra_worst_loss_by_arm.png", "extra_device0_share.png")`; `main(argv=None) -> list[Path]` with `--runs` and `--out` as in `plot_main.py`.

- [ ] **Step 1: Write the failing test**, modelled on `tests/test_plot_main.py`: fake folders for 10 seeds, `main([...])` returns two existing non-empty PNG paths; device 0's computed share for a fake arm whose every `own_weight` is `[0.7, 0.1, 0.1, 0.1, 0, 0, 0, 0]` is 0.7 (expose `device0_share(run_dirs) -> float` for this). A failed run (`null` worst) is skipped in the first figure without error.

- [ ] **Step 2: Run to see it fail**

- [ ] **Step 3: Implement**, reusing `plot_main`'s helpers by loading it with `importlib` (`_fig`, `_save`, `_dots_with_ci`, the ink colours). Six arms, six colours; the share figure has the 0.25 "equal share" line.

- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/test_plot_extra.py -q`; expected: pass.

- [ ] **Step 5: Commit** `feat: figures for the extra arms`

---

### Task 11: Final check and the run sheet

**Files:**
- Modify: `docs/midway/notes.md` (append a short "Extra arms: how to run" block)

- [ ] **Step 1: Full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass; `git diff 8b65c10 --stat -- referee/flower_app scripts/main_experiment.py scripts/plot_main.py` prints nothing.

- [ ] **Step 2: Append the run sheet to `docs/midway/notes.md`**

```markdown
### Extra arms: how to run

1. This machine: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/extra_experiment.py --dev-grid 2>&1 | tee -a runs/extra_dev.log` (6 runs, about 2 h).
2. `cp runs/extra_dev/summary.json docs/midway/fedprox_mu.json`, commit it, push. This commit is the run commit.
3. Teammate's machine, on the run commit: `python scripts/extra_experiment.py --seeds 0,1,2,3,4 2>&1 | tee -a runs/extra_s0-4.log`
4. This machine: `... scripts/extra_experiment.py --seeds 5,6,7,8,9 2>&1 | tee -a runs/extra_s5-9.log`
5. Copy the teammate's `runs/extra/` here, then `--summarize-only`, `cp runs/extra/summary.json docs/midway/extra_summary.json`, `python scripts/plot_extra.py`.
6. A bug in one arm after its runs finished: fix, commit, then `--redo-arm <label> --seeds ...` on each machine.
```

- [ ] **Step 3: Commit** `docs: run sheet for the extra arms`
