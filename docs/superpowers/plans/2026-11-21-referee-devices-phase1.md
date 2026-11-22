# Referee Devices Phase 1 (to the Midway report) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Referee Devices training round, show the 5-node minimum demo converging in Flower, and run the 8-node, 5-seed pilot that decides whether the project continues with referee mixing.

**Architecture:** A framework-free Python package `referee/` holds every piece of logic (data split, model, propose, score, mix, audit, round engine) and is unit-tested on a tiny randomly initialised model, so tests need no download and no GPU. Seed sweeps run through the in-process engine; a thin Flower layer wraps the same functions for the demo and for the real CPU referee. The mixing rule is a swappable function so the pre-declared fallback can replace it.

**Tech Stack:** Python 3.11, PyTorch, Hugging Face `transformers` + `peft` + `datasets`, `bitsandbytes` (GPU 4-bit only), SciPy (`linprog`, HiGHS), Flower (`flwr`), pytest, matplotlib.

**Spec:** [docs/superpowers/specs/2026-11-21-referee-devices-v2-design.md](../specs/2026-11-21-referee-devices-v2-design.md). Read it and [HACKATHON_INFO.md](../../../HACKATHON_INFO.md) before starting.

**Out of this plan (Phase 2, written after the pilot gate):** main experiment at 10 seeds, FedProx, FedMGDA+, AAggFF, HO-FL, dropout sweep, ablations, hard split, lying referee, cost table with prediction, weak-device proposal (§5.2), finals demo.

## Global Constraints

- Model `facebook/opt-125m`; LoRA via PEFT; only `lora_B` trains, `lora_A` frozen at a shared seeded initialisation.
- Dataset AG News; Dirichlet label split; one capable node holds 60% of the training examples.
- Mixing: `w ≥ 0`, `Σw ≤ 1`, worst-off quarter (`tail_frac = 0.25`), `λ = 1`, each gain cut by one standard error; all-zero `w` applies no update.
- Proposals are rescaled to the median proposal norm before scoring and mixing.
- Three disjoint seed sets. Main experiment: `0–9`. Pilot: `100–104`. Development and tuning: `200–201`. All tuning, smoke runs and checks on the real model use dev seeds only; a pilot seed is run exactly once, by `scripts/pilot.py`, after the freeze. (Unit tests on the tiny model may use any seed.)
- Win rule (fixed before any run): worst-device test loss over all devices, on each device's held-out test split that no referee scores, averaged over the last 3 rounds, strictly lower.
- Pilot gate: referee mixing wins ≥ 4 of 5 seeds against **both** uniform mixing and the trainers-only-rows program, on the 8-node setup (4 trainers + 4 inference-only).
- A single run stays under 1 hour on a T4.
- Do not copy code from the HO-FL repository (no licence file).
- Before timing or memory measurements, stop background updaters and other heavy processes.

## Decisions made in this plan (check these)

1. **Two transports, one logic.** Seed sweeps use the in-process engine (fast, deterministic). Flower runs the 5-node demo and the real referee. Both call the same `referee/` functions.
2. **Flower round mapping.** Flower's fit phase = Propose, evaluate phase = Score, and the strategy mixes when evaluate results arrive. Flower's strategy API has changed between releases; the implementer pins the installed version in `pyproject.toml` and follows that version's docs.
3. **Scores are paired.** A device uploads its base loss, and for each proposal the mean and standard error of the per-example loss *difference* on the same batch. Same K+1 forward passes as the abstract; tighter error bars.
4. **A device's own proposal counts as zero gain for itself**, so a trainer gains weight only by helping others.
5. **Classification without a new head.** Prompt `"Article: {text}\nTopic:"`; loss is cross-entropy over the first tokens of `" World"`, `" Sports"`, `" Business"`, `" Technology"` at the last position.
6. **Starting hyperparameters** (tune only on pilot seeds): LoRA `r=8`, `alpha=16`, targets `q_proj`,`v_proj`, dropout 0; `max_len=128`; train batch 16; scoring batch 64; lr `5e-4`; 30 rounds; local steps 20 for the 60% node, 10 for other trainers; Dirichlet `alpha=0.5`.

## File Structure

```
pyproject.toml
referee/
  __init__.py
  config.py        RunConfig dataclass, load/save JSON
  data.py          AG News loading, tokenising, device partition
  model.py         build model, read/write LoRA-B vector, label loss
  propose.py       local training of B, median-norm rescale
  score.py         per-device paired scoring of proposals
  mix.py           the linear program, absent-referee fill
  arms.py          fedavg / uniform / referee / referee_trainers_only
  audit.py         per-round JSONL log, leave-one-referee-out
  metrics.py       worst-device loss, paired wins, bootstrap interval
  engine.py        in-process round loop, writes runs/<name>/
  flower_app/
    client.py      Flower client wrapping propose + score
    strategy.py    Flower strategy wrapping arms + audit
scripts/
  run.py               one run from a config
  pilot.py             5 seeds x 3 arms, prints gate verdict
  agreement_check.py   fp32 vs 4-bit vs CPU referee agreement
  memcap_probe.sh      peak memory of train vs score, capped run
  plot_curves.py       per-device loss/accuracy vs round
tests/
  conftest.py      tiny OPT model + synthetic batches
  test_*.py        one per module
docs/midway/report.md
```

## Review Focus

1. **Every referee absent in a round** (dropout, crash): expect no update that round and a logged reason, not an exception. Test in Task 5.
2. **A device reports NaN or infinite loss** (possible with 4-bit): expect that device's row dropped for the round and logged. Test in Task 5.
3. **Only one proposal arrives** (other trainers absent): expect rescale and mixing to work with K=1. Test in Tasks 3 and 5.
4. **A zero-norm proposal** (trainer ran 0 steps): expect no division by zero; the proposal stays zero. Test in Task 3.
5. **Dirichlet gives a device almost no data**: expect the partition to guarantee a minimum per device per split. Test in Task 1.

---

### Task 1: Project skeleton, config, data partition

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `referee/__init__.py`, `referee/config.py`, `referee/data.py`
- Test: `tests/test_config.py`, `tests/test_data.py`

**Interfaces:**
- Produces:
  - `RunConfig` dataclass with fields and defaults: `name: str`, `seed: int`, `arm: str = "referee"`, `n_trainers: int = 2`, `n_infer_only: int = 3`, `rounds: int = 30`, `local_steps: list[int] | None = None` (None → 20 for device 0, 10 for others), `lr: float = 5e-4`, `train_batch: int = 16`, `score_batch: int = 64`, `max_len: int = 128`, `dirichlet_alpha: float = 0.5`, `big_share: float = 0.6`, `lam: float = 1.0`, `tail_frac: float = 0.25`, `se_cut: float = 1.0`, `infer_quant: str = "4bit"`, `max_train: int = 20000`, `max_test: int = 4000`, `out_dir: str = "runs"`. Methods `to_json(path)`, `RunConfig.from_json(path)`. Property `n_devices`.
  - `partition(labels: np.ndarray, n_devices: int, alpha: float, big_share: float, seed: int, min_per_device: int = 64) -> list[np.ndarray]` returning disjoint index arrays; device 0 is the big node.
  - `split_device(idx: np.ndarray, seed: int) -> dict[str, np.ndarray]` with keys `"train"`, `"val"`, `"test"` in proportions 70/15/15, disjoint.
  - `load_agnews(cfg: RunConfig, tokenizer) -> tuple[Dataset, Dataset]` (train, test) tokenised with the Decision 5 prompt, columns `input_ids`, `attention_mask`, `label`.
  - Device ordering everywhere: indices `0..n_trainers-1` are trainers, the rest inference-only.

- [ ] **Step 1: Set up the repository.** Run `git init`; write `pyproject.toml` (package `referee`, Python `>=3.11`, dependencies from the Tech Stack line, pytest config `testpaths=["tests"]`); `.gitignore` covering `runs/`, `.venv/`, `__pycache__/`, `*.pt`. Create the venv and install with `pip install -e ".[dev]"`. Record resolved versions with `pip freeze > requirements.lock.txt`.

- [ ] **Step 2: Write the failing tests**

```python
# tests/test_data.py
def test_partition_disjoint_and_complete():
    labels = np.random.default_rng(0).integers(0, 4, 8000)
    parts = partition(labels, 8, alpha=0.5, big_share=0.6, seed=1)
    allidx = np.concatenate(parts)
    assert len(allidx) == len(set(allidx)) == 8000

def test_big_node_holds_sixty_percent():
    labels = np.random.default_rng(0).integers(0, 4, 8000)
    parts = partition(labels, 8, 0.5, 0.6, seed=1)
    assert abs(len(parts[0]) / 8000 - 0.6) < 0.01

def test_min_per_device_enforced():
    labels = np.random.default_rng(0).integers(0, 4, 8000)
    parts = partition(labels, 8, alpha=0.01, big_share=0.6, seed=3)
    assert min(len(p) for p in parts) >= 64

def test_partition_deterministic():
    labels = np.random.default_rng(0).integers(0, 4, 8000)
    a = partition(labels, 5, 0.5, 0.6, seed=7); b = partition(labels, 5, 0.5, 0.6, seed=7)
    assert all((x == y).all() for x, y in zip(a, b))

def test_split_device_disjoint():
    s = split_device(np.arange(1000), seed=0)
    assert len(set(s["train"]) | set(s["val"]) | set(s["test"])) == 1000
    assert len(s["val"]) == 150 and len(s["test"]) == 150

# tests/test_config.py
def test_config_roundtrip(tmp_path):
    c = RunConfig(name="x", seed=100, n_trainers=4, n_infer_only=4)
    c.to_json(tmp_path / "c.json")
    assert RunConfig.from_json(tmp_path / "c.json") == c and c.n_devices == 8
```

- [ ] **Step 3: Run tests, expect failure.** `pytest tests/test_data.py tests/test_config.py -v` → FAIL, import errors.

- [ ] **Step 4: Implement `config.py` and `data.py`.** In `partition`: give device 0 a uniform random `big_share` of all indices; split the remainder across devices `1..n-1` by per-class Dirichlet(`alpha`) proportions; then move examples from the largest of those devices to any device below `min_per_device`.

- [ ] **Step 5: Run tests, expect pass.** Same command → all PASS.

- [ ] **Step 6: Commit.** `git add -A && git commit -m "feat: project skeleton, config, device partition"`

---

### Task 2: Model, LoRA-B vector, label loss

**Files:**
- Create: `referee/model.py`, `tests/conftest.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Produces:
  - `build_model(quant: str = "fp32", device: str = "cpu", base=None, a_seed: int = 0) -> torch.nn.Module`. `quant` in `{"fp32", "8bit", "4bit"}`. `base` is an optional already-constructed `OPTForCausalLM` (tests pass a tiny one); otherwise loads `facebook/opt-125m`. Applies LoRA (Decision 6), seeds `lora_A` from `a_seed`, sets `requires_grad=False` on everything except `lora_B`.
  - `get_b(model) -> torch.Tensor` flat float32 CPU vector of all `lora_B` weights in sorted parameter-name order. `set_b(model, vec: torch.Tensor) -> None`.
  - `label_token_ids(tokenizer) -> list[int]` (Decision 5 label words).
  - `label_loss(model, batch: dict, label_ids: list[int]) -> torch.Tensor` per-example cross-entropy over the 4 label logits at each example's last non-pad position. `label_acc(model, batch, label_ids) -> float`.
  - `conftest.py` fixtures: `tiny_model` (an `OPTForCausalLM` from `OPTConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2, ffn_dim=64, num_attention_heads=2, word_embed_proj_dim=32, max_position_embeddings=64)` passed through `build_model(base=...)`), `label_ids = [10, 11, 12, 13]`, `make_batch(n, seed)` returning random `input_ids` of length 16, full `attention_mask`, random `label` in 0..3.

- [ ] **Step 1: Write the failing tests**

```python
def test_only_lora_b_trains(tiny_model):
    names = [n for n, p in tiny_model.named_parameters() if p.requires_grad]
    assert names and all("lora_B" in n for n in names)

def test_b_roundtrip(tiny_model):
    v = torch.randn_like(get_b(tiny_model)); set_b(tiny_model, v)
    assert torch.equal(get_b(tiny_model), v)

def test_shared_a_init(tiny_base_factory):
    a = build_model(base=tiny_base_factory(), a_seed=0); b = build_model(base=tiny_base_factory(), a_seed=0)
    pa = {n: p for n, p in a.named_parameters() if "lora_A" in n}
    pb = {n: p for n, p in b.named_parameters() if "lora_A" in n}
    assert all(torch.equal(pa[n], pb[n]) for n in pa)

def test_label_loss_shape_and_finite(tiny_model, make_batch, label_ids):
    loss = label_loss(tiny_model, make_batch(8, 0), label_ids)
    assert loss.shape == (8,) and torch.isfinite(loss).all()

def test_changing_b_changes_the_loss(tiny_model, make_batch, label_ids):
    set_b(tiny_model, torch.zeros_like(get_b(tiny_model)))
    l0 = label_loss(tiny_model, make_batch(8, 0), label_ids)
    set_b(tiny_model, torch.ones_like(get_b(tiny_model)))
    l1 = label_loss(tiny_model, make_batch(8, 0), label_ids)
    assert not torch.allclose(l0, l1)
```

(`tiny_base_factory` is a fixture returning a function that builds a fresh tiny `OPTForCausalLM` after `torch.manual_seed(0)`.)

- [ ] **Step 2: Run, expect failure.** `pytest tests/test_model.py -v`
- [ ] **Step 3: Implement `model.py` and the fixtures.** 4-bit and 8-bit load through `BitsAndBytesConfig` and require CUDA; raise a clear `RuntimeError` if requested without it.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Real-model smoke check.** `python -c "from referee.model import *; m=build_model(); print(get_b(m).numel())"` → prints `147456`.
- [ ] **Step 6: Commit.** `git commit -am "feat: model wrapper, LoRA-B vector, label loss"`

---

### Task 3: Propose (local training and median rescale)

**Files:**
- Create: `referee/propose.py`
- Test: `tests/test_propose.py`

**Interfaces:**
- Consumes: `get_b`, `set_b`, `label_loss` (Task 2).
- Produces:
  - `train_proposal(model, b_global: torch.Tensor, batches: Iterable[dict], steps: int, lr: float, label_ids: list[int]) -> torch.Tensor`: sets B to `b_global`, runs `steps` AdamW steps on mean `label_loss`, returns `get_b(model) - b_global`. Leaves the model at `b_global` on exit.
  - `rescale_to_median(deltas: list[torch.Tensor]) -> list[torch.Tensor]`: scales each non-zero delta to the median norm of the non-zero deltas.

- [ ] **Step 1: Write the failing tests**

```python
def test_training_reduces_loss(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone(); batch = make_batch(16, 0)
    before = label_loss(tiny_model, batch, label_ids).mean()
    d = train_proposal(tiny_model, b0, [batch] * 30, steps=30, lr=1e-2, label_ids=label_ids)
    assert torch.equal(get_b(tiny_model), b0)          # model restored
    set_b(tiny_model, b0 + d)
    assert label_loss(tiny_model, batch, label_ids).mean() < before

def test_rescale_equalises_norms():
    ds = [torch.ones(10), 5 * torch.ones(10), 9 * torch.ones(10)]
    out = rescale_to_median(ds)
    assert all(torch.isclose(o.norm(), ds[1].norm()) for o in out)

def test_rescale_single_proposal_unchanged():
    d = torch.arange(4.0); assert torch.equal(rescale_to_median([d])[0], d)

def test_rescale_zero_norm_stays_zero():
    out = rescale_to_median([torch.zeros(4), torch.ones(4)])
    assert torch.equal(out[0], torch.zeros(4)) and torch.isfinite(out[1]).all()
```

- [ ] **Step 2: Run, expect failure.** `pytest tests/test_propose.py -v`
- [ ] **Step 3: Implement `propose.py`.**
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit.** `git commit -am "feat: propose step with median-norm rescale"`

---

### Task 4: Score (paired gains with standard errors)

**Files:**
- Create: `referee/score.py`
- Test: `tests/test_score.py`

**Interfaces:**
- Consumes: `get_b`, `set_b`, `label_loss`.
- Produces:
  - `@dataclass ScoreRow: base_loss: float; gains: np.ndarray; se: np.ndarray` (both length K).
  - `score_proposals(model, b_global: torch.Tensor, deltas: list[torch.Tensor], batch: dict, label_ids: list[int], own_idx: int | None = None) -> ScoreRow`. Runs under `torch.no_grad()`: one forward pass at `b_global`, one per proposal at `b_global + delta_k`. `gains[k] = mean(loss_base - loss_k)` per example; `se[k] = std(loss_base - loss_k, ddof=1) / sqrt(n)`. For `own_idx`, `gains = 0`, `se = 0`, and no forward pass is spent. Restores `b_global`.

- [ ] **Step 1: Write the failing tests**

```python
def test_helpful_proposal_scores_positive(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone(); batch = make_batch(32, 0)
    good = train_proposal(tiny_model, b0, [batch] * 30, 30, 1e-3, label_ids)
    row = score_proposals(tiny_model, b0, [good, -good], batch, label_ids)
    assert row.gains[0] > 0 > row.gains[1] and (row.se > 0).all()

def test_own_proposal_is_zero(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone(); d = torch.randn_like(b0) * 0.1
    row = score_proposals(tiny_model, b0, [d, d], make_batch(8, 0), label_ids, own_idx=0)
    assert row.gains[0] == 0 and row.se[0] == 0 and row.gains[1] != 0

def test_no_gradients_and_model_restored(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone()
    score_proposals(tiny_model, b0, [torch.randn_like(b0)], make_batch(8, 0), label_ids)
    assert torch.equal(get_b(tiny_model), b0)
    assert all(p.grad is None for p in tiny_model.parameters())
```

- [ ] **Step 2: Run, expect failure.** `pytest tests/test_score.py -v`
- [ ] **Step 3: Implement `score.py`.**
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit.** `git commit -am "feat: paired scoring of proposals"`

---

### Task 5: Mix (the linear program) and aggregation arms

**Files:**
- Create: `referee/mix.py`, `referee/arms.py`
- Test: `tests/test_mix.py`, `tests/test_arms.py`

**Interfaces:**
- Consumes: `ScoreRow` (Task 4).
- Produces:
  - `@dataclass MixResult: w: np.ndarray; predicted: np.ndarray; objective: float; used_rows: np.ndarray; note: str`.
  - `solve_mix(excess: np.ndarray, gains: np.ndarray, se: np.ndarray, lam: float = 1.0, tail_frac: float = 0.25, se_cut: float = 1.0, present: np.ndarray | None = None) -> MixResult`. `excess[i]` is device i's current loss minus its round-0 loss; `gains`, `se` are `N×K`; `present` is a boolean mask of devices that reported this round.
  - `aggregate(arm: str, deltas: list[torch.Tensor], n_examples: list[int], rows: list[ScoreRow | None], excess: np.ndarray, n_trainers: int, cfg: RunConfig) -> tuple[torch.Tensor, MixResult]`. Arms: `"fedavg"` (raw deltas, weights ∝ `n_examples`), `"uniform"` (rescaled, weights `1/K`), `"referee"` (rescaled, `solve_mix` on all rows), `"referee_trainers_only"` (rescaled, `solve_mix` on the first `n_trainers` rows only). `rows[i] is None` means device i was absent.

The program, with `c = gains − se_cut·se` and `p_i = excess_i − Σ_k w_k c_ik`:

```
minimise   t + (1/(tail_frac·N)) Σ_i u_i  +  lam·(1/N) Σ_i p_i
subject to u_i ≥ p_i − t,  u_i ≥ 0,  w_k ≥ 0,  Σ_k w_k ≤ 1
```

Solve with `scipy.optimize.linprog(method="highs")`; variables are `w` (K), `t` (free), `u` (N).

Row handling, in this order:
1. A present row containing NaN or infinity is dropped (`note` records the device).
2. An absent row is filled: `c_ik = min` over present rows of `c_ik`, and its `excess` is the last value passed for that device.
3. If no present row remains, return `w = 0` with `note="no referees present"`.

- [ ] **Step 1: Write the failing tests**

```python
Z = lambda n, k: np.zeros((n, k))

def test_proposal_that_helps_everyone_gets_all_weight():
    g = np.array([[1.0, 0.0]] * 4)
    r = solve_mix(np.zeros(4), g, Z(4, 2))
    assert np.allclose(r.w, [1, 0], atol=1e-6)

def test_all_harmful_means_no_update():
    r = solve_mix(np.zeros(4), -np.ones((4, 2)), Z(4, 2))
    assert np.allclose(r.w, 0, atol=1e-6)

def test_worst_off_device_is_protected():
    # P0 helps three devices by 2 but hurts the worst-off one by 1; P1 helps all by 0.5
    g = np.array([[2, .5], [2, .5], [2, .5], [-1, .5]])
    r = solve_mix(np.array([0, 0, 0, 1.0]), g, Z(4, 2))
    assert np.allclose(r.w, [0, 1], atol=1e-6)

def test_gain_inside_one_standard_error_is_ignored():
    r = solve_mix(np.zeros(4), np.full((4, 1), 0.5), np.full((4, 1), 0.6))
    assert np.allclose(r.w, 0, atol=1e-6)

def test_weights_are_feasible_on_random_tables():
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = solve_mix(rng.normal(size=8), rng.normal(size=(8, 4)), rng.random((8, 4)))
        assert (r.w >= -1e-9).all() and r.w.sum() <= 1 + 1e-9

def test_single_proposal():
    r = solve_mix(np.zeros(4), np.ones((4, 1)), Z(4, 1))
    assert np.allclose(r.w, [1], atol=1e-6)

def test_absent_referee_gets_worst_present_score():
    g = np.array([[1.0, 1.0], [1.0, -1.0], [9.0, 9.0]])   # row 2 absent; its values must be ignored
    present = np.array([True, True, False])
    r = solve_mix(np.zeros(3), g, Z(3, 2), present=present)
    assert np.allclose(r.w, [1, 0], atol=1e-6)

def test_no_referees_present_means_no_update():
    r = solve_mix(np.zeros(3), np.ones((3, 2)), Z(3, 2), present=np.zeros(3, bool))
    assert np.allclose(r.w, 0) and "no referees" in r.note

def test_nan_row_is_dropped_and_noted():
    g = np.array([[1.0, 0.0], [np.nan, 0.0], [1.0, 0.0]])
    r = solve_mix(np.zeros(3), g, Z(3, 2))
    assert np.allclose(r.w, [1, 0], atol=1e-6) and "1" in r.note

# tests/test_arms.py
def test_fedavg_weights_follow_data_size():
    d = [torch.ones(3), 3 * torch.ones(3)]
    upd, r = aggregate("fedavg", d, [60, 40], [None] * 4, np.zeros(4), 2, RunConfig(name="t", seed=0))
    assert torch.allclose(upd, torch.full((3,), 0.6 * 1 + 0.4 * 3))

def test_uniform_uses_rescaled_equal_weights():
    d = [torch.ones(3), 3 * torch.ones(3)]
    upd, r = aggregate("uniform", d, [60, 40], [None] * 4, np.zeros(4), 2, RunConfig(name="t", seed=0))
    assert np.allclose(r.w, [0.5, 0.5]) and torch.allclose(upd, torch.full((3,), 2.0))

def test_trainers_only_ignores_inference_rows():
    # inference-only rows (2,3) say P0 is harmful; trainers-only must not see that
    rows = [ScoreRow(0, np.array([0, 0.0]), np.zeros(2)), ScoreRow(0, np.array([1.0, 0]), np.zeros(2)),
            ScoreRow(0, np.array([-5.0, 0]), np.zeros(2)), ScoreRow(0, np.array([-5.0, 0]), np.zeros(2))]
    d = [torch.ones(3), torch.ones(3)]; cfg = RunConfig(name="t", seed=0)
    _, a = aggregate("referee_trainers_only", d, [1, 1], rows, np.zeros(4), 2, cfg)
    _, b = aggregate("referee", d, [1, 1], rows, np.zeros(4), 2, cfg)
    assert a.w[0] > 0.5 and b.w[0] < 1e-6
```

- [ ] **Step 2: Run, expect failure.** `pytest tests/test_mix.py tests/test_arms.py -v`
- [ ] **Step 3: Implement `mix.py`, then `arms.py`.**
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit.** `git commit -am "feat: mixing program and aggregation arms"`

---

### Task 6: Audit log and metrics

**Files:**
- Create: `referee/audit.py`, `referee/metrics.py`
- Test: `tests/test_audit.py`, `tests/test_metrics.py`

**Interfaces:**
- Consumes: `solve_mix`, `MixResult`.
- Produces:
  - `leave_one_out(excess, gains, se, cfg) -> np.ndarray` length N: L1 distance between the full `w` and the `w` solved with device i marked absent.
  - `class AuditLog(path)`: `.write(round: int, mix: MixResult, excess, gains, se, loo, proposer_norms)` appends one JSON line with keys `round, w, share, no_update, excess, gains, se, predicted, loo, note`; `share = w / w.sum()` or zeros; `no_update = bool(w.sum() < 1e-9)`. `.set_realised(round, realised: list[float])` appends a line `{"round", "realised"}`. `read_audit(path) -> list[dict]` merges them by round.
  - `recompute_w(record: dict, cfg) -> np.ndarray`: re-solves from a logged record (replay).
  - `worst_device_loss(per_round: np.ndarray, last_k: int = 3) -> float` where `per_round` is `rounds × devices`: mean over the last `last_k` rounds of the per-round max over devices.
  - `paired_wins(ours: np.ndarray, theirs: np.ndarray) -> int` (count of `ours < theirs`).
  - `bootstrap_ci(diffs: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]` 95% percentile interval of the mean.

- [ ] **Step 1: Write the failing tests**

```python
def test_replay_reproduces_logged_weights(tmp_path):
    rng = np.random.default_rng(1); cfg = RunConfig(name="t", seed=0)
    e, g, s = rng.normal(size=8), rng.normal(size=(8, 4)), rng.random((8, 4)) * 0.1
    m = solve_mix(e, g, s); log = AuditLog(tmp_path / "a.jsonl")
    log.write(0, m, e, g, s, leave_one_out(e, g, s, cfg), [1.0] * 4)
    rec = read_audit(tmp_path / "a.jsonl")[0]
    assert np.allclose(recompute_w(rec, cfg), m.w, atol=1e-6)

def test_leave_one_out_flags_the_decisive_referee():
    g = np.array([[2.0, 1.0], [2.0, 1.0], [-3.0, 1.0]])   # P0 is best for 0 and 1; only device 2 objects
    loo = leave_one_out(np.zeros(3), g, np.zeros((3, 2)), RunConfig(name="t", seed=0))
    assert loo.argmax() == 2

def test_worst_device_loss_last_three_rounds():
    x = np.array([[9, 9], [1, 2], [1, 4], [1, 3]])
    assert worst_device_loss(x, 3) == 3.0

def test_paired_wins_strict():
    assert paired_wins(np.array([1, 2, 3.0]), np.array([2, 2, 4.0])) == 2

def test_bootstrap_ci_excludes_zero_for_clear_effect():
    lo, hi = bootstrap_ci(np.full(10, -0.5) + np.random.default_rng(0).normal(0, 0.05, 10))
    assert hi < 0
```

- [ ] **Step 2: Run, expect failure.** `pytest tests/test_audit.py tests/test_metrics.py -v`
- [ ] **Step 3: Implement both modules.**
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit.** `git commit -am "feat: audit log with replay, metrics"`

---

### Task 7: Round engine and single-run script

**Files:**
- Create: `referee/engine.py`, `scripts/run.py`, `scripts/plot_curves.py`
- Test: `tests/test_engine.py`

**Interfaces:**
- Consumes: everything from Tasks 1–6.
- Produces:
  - `@dataclass Device: idx: int; is_trainer: bool; model; train: Dataset | None; val: Dataset; test: Dataset; n_train: int`.
  - `build_devices(cfg: RunConfig, base_factory=None) -> list[Device]` (`base_factory` lets tests inject tiny models and synthetic data; trainers share one fp32 model object, inference-only devices share one `cfg.infer_quant` model object, since B is set before every use).
  - `run_round(r: int, devices, b_global: torch.Tensor, excess_state: np.ndarray, cfg, audit: AuditLog, rng) -> torch.Tensor` (new `b_global`).
  - `run(cfg: RunConfig, base_factory=None) -> pathlib.Path`: seeds Python/NumPy/torch from `cfg.seed`; writes `runs/<cfg.name>/config.json`, `metrics.jsonl` (one line per round: `round`, `test_loss` list per device, `test_acc` list per device, `seconds`), `audit.jsonl`. Round 0 metrics are logged before any update. Realised gain for round r is each device's validation-batch loss change measured at round r+1's base pass.
  - `scripts/run.py --config <json>` or flags mirroring `RunConfig` fields. `scripts/plot_curves.py <run_dir>` saves `curves.png` (per-device test loss and accuracy vs round, trainers solid, inference-only dashed).
- Each device draws one validation batch per round (seeded); the test split is never used for scoring.

- [ ] **Step 1: Write the failing tests**

```python
def test_tiny_run_writes_logs_and_converges(tmp_path, tiny_factory):
    cfg = RunConfig(name="t", seed=100, rounds=6, n_trainers=2, n_infer_only=3,
                    lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))
    d = run(cfg, base_factory=tiny_factory)
    m = [json.loads(l) for l in open(d / "metrics.jsonl")]
    assert len(m) == 7 and len(m[0]["test_loss"]) == 5
    assert np.mean(m[-1]["test_loss"]) < np.mean(m[0]["test_loss"])
    assert len(read_audit(d / "audit.jsonl")) == 6

def test_same_seed_same_result(tmp_path, tiny_factory):
    a = run(RunConfig(name="a", seed=100, rounds=3, infer_quant="fp32", out_dir=str(tmp_path)), tiny_factory)
    b = run(RunConfig(name="b", seed=100, rounds=3, infer_quant="fp32", out_dir=str(tmp_path)), tiny_factory)
    load = lambda d: [json.loads(l)["test_loss"] for l in open(d / "metrics.jsonl")]
    assert load(a) == load(b)

@pytest.mark.parametrize("arm", ["fedavg", "uniform", "referee", "referee_trainers_only"])
def test_every_arm_runs(tmp_path, tiny_factory, arm):
    run(RunConfig(name=arm, seed=100, rounds=2, arm=arm, infer_quant="fp32", out_dir=str(tmp_path)), tiny_factory)
```

(`tiny_factory` is a conftest fixture supplying tiny models plus a learnable synthetic dataset: label determined by the first token.)

- [ ] **Step 2: Run, expect failure.** `pytest tests/test_engine.py -v`
- [ ] **Step 3: Implement `engine.py`, `scripts/run.py`, `scripts/plot_curves.py`.**
- [ ] **Step 4: Run, expect pass.** Then the full suite: `pytest -q` → all PASS.
- [ ] **Step 5: First real run (GPU).** `python scripts/run.py --name mv5 --seed 200 --arm referee` then `python scripts/plot_curves.py runs/mv5`. Expected: finishes in under 1 hour on a T4; mean test accuracy at the last round above 0.80; `curves.png` shows every device's loss falling. If accuracy is below 0.80, tune `lr`, `local_steps` or `rounds` on dev seeds 200–201 only, and record the final values in `RunConfig` defaults.
- [ ] **Step 6: Noise floor.** Run `mv5` again as `mv5b` with the same seed; record the difference in final worst-device loss in `docs/midway/notes.md`.
- [ ] **Step 7: Commit.** `git commit -am "feat: round engine, run script, curves; first 5-node run"`

---

### Task 8: Referee-agreement check and memory-cap probe

**Files:**
- Create: `scripts/agreement_check.py`, `scripts/memcap_probe.sh`, `scripts/peak_mem.py`
- Test: `tests/test_agreement.py`

**Interfaces:**
- Consumes: `build_model`, `score_proposals`, `train_proposal`, a finished run directory.
- Produces:
  - `agreement(rows_a: list[ScoreRow], rows_b: list[ScoreRow]) -> dict` with keys `spearman` (mean rank correlation of gains across proposals, per batch), `mean_abs_diff`, `mean_abs_gain`, `mean_se`, `ratio = mean_abs_diff / mean_abs_gain`.
  - `scripts/agreement_check.py --seed 200 --rounds 5 --out docs/midway/agreement.json`: trains 4 proposals per round for 5 rounds; each round scores the same 8 validation batches with an fp32 GPU model, a 4-bit GPU model, and an fp32 CPU model; writes the three pairwise `agreement` dicts.
  - `scripts/peak_mem.py {train|score}`: runs one trainer's local steps or one referee's scoring pass on CPU with the real model and Decision 6 sizes, then prints `PEAK_RSS_MB=<n>` from `resource.getrusage`.
  - `scripts/memcap_probe.sh <cap>`: runs both `peak_mem.py` modes under `systemd-run --scope --user -q -p MemoryMax=<cap> -p MemorySwapMax=0` and prints which survived.

- [ ] **Step 1: Write the failing test**

```python
def test_agreement_of_identical_rows_is_perfect():
    rows = [ScoreRow(1.0, np.array([0.3, -0.1, 0.2]), np.full(3, 0.05)) for _ in range(4)]
    a = agreement(rows, rows)
    assert a["spearman"] == 1.0 and a["mean_abs_diff"] == 0 and a["ratio"] == 0

def test_agreement_detects_reversed_ranking():
    a = [ScoreRow(1.0, np.array([0.3, 0.2, 0.1]), np.full(3, 0.05))]
    b = [ScoreRow(1.0, np.array([0.1, 0.2, 0.3]), np.full(3, 0.05))]
    assert agreement(a, b)["spearman"] == -1.0
```

- [ ] **Step 2: Run, expect failure.** `pytest tests/test_agreement.py -v`
- [ ] **Step 3: Implement** the `agreement` function (in `scripts/agreement_check.py`, importable) and the three scripts.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Run the agreement check on an RTX laptop.** `python scripts/agreement_check.py --seed 200 --rounds 5 --out docs/midway/agreement.json`. **Decision rule:** if fp32-vs-4bit `spearman ≥ 0.8` and `ratio ≤ 0.5`, keep `infer_quant="4bit"`. Otherwise rerun with `score_batch=128`; if it still fails, set the default `infer_quant` to `"8bit"`. Write the outcome and the numbers in `docs/midway/notes.md`.
  - Note: the script always writes the per-batch record `docs/midway/agreement_sb<score_batch>.json` (e.g. `agreement_sb64.json`, `agreement_sb128.json`), which `scripts/pilot.py` reads; `--out` only adds a copy.
- [ ] **Step 6: Measure peaks on the no-GPU laptop** (or an RTX laptop with `CUDA_VISIBLE_DEVICES=""`). `python scripts/peak_mem.py train` and `python scripts/peak_mem.py score`; record both. If train peak ≥ 1.3 × score peak, pick a cap midway between them and run `scripts/memcap_probe.sh <cap>`; expected output: train killed, score survived. If the gap is smaller, record "table only, no live crash" in the notes. On Windows, run the same inside WSL, or use `docker run --memory <cap> --memory-swap <cap>`.
- [ ] **Step 7: Commit.** `git commit -am "feat: referee agreement check and memory-cap probe, with results"`

---

### Task 9: Flower demo (5 nodes) and the real CPU referee

**Files:**
- Create: `referee/flower_app/__init__.py`, `referee/flower_app/client.py`, `referee/flower_app/strategy.py`, `scripts/flower_demo.md`
- Test: `tests/test_flower_parity.py`

**Interfaces:**
- Consumes: `train_proposal`, `score_proposals`, `aggregate`, `AuditLog`, `build_devices`.
- Produces: a Flower app whose fit phase calls `train_proposal` on trainers, whose evaluate phase sends the rescaled proposals and calls `score_proposals` on every device, and whose strategy calls `aggregate` and writes the same `metrics.jsonl` and `audit.jsonl` as the engine. Payloads: B and deltas as float32 NumPy arrays; a `ScoreRow` as three arrays. Inference-only clients return no update from fit.

- [ ] **Step 1: Read the installed Flower version's docs** for custom strategies, simulation, and connecting a client from a second machine. Note the version in `scripts/flower_demo.md`.
- [ ] **Step 2: Write the failing test**

```python
def test_flower_simulation_matches_engine(tmp_path, tiny_factory):
    cfg = RunConfig(name="e", seed=100, rounds=3, infer_quant="fp32", out_dir=str(tmp_path))
    e = run(cfg, tiny_factory)
    f = run_flower_simulation(dataclasses.replace(cfg, name="f"), tiny_factory)   # from referee.flower_app
    ea, fa = read_audit(e / "audit.jsonl"), read_audit(f / "audit.jsonl")
    assert all(np.allclose(x["w"], y["w"], atol=1e-4) for x, y in zip(ea, fa))
```

- [ ] **Step 3: Run, expect failure.** `pytest tests/test_flower_parity.py -v`
- [ ] **Step 4: Implement** `client.py`, `strategy.py`, and `run_flower_simulation(cfg, base_factory=None) -> Path`.
- [ ] **Step 5: Run, expect pass.** If exact parity is blocked by Flower's client ordering, make both paths order devices by `idx` before aggregating; do not loosen the tolerance.
- [ ] **Step 6: Run the 5-node demo in Flower on the real model.** Expected: curves match the Task 7 `mv5` run in shape; every device's loss falls.
- [ ] **Step 7: Connect the real referee.** Two laptops on a phone hotspot or cable: laptop 1 runs the server and four simulated devices; laptop 2 (no GPU, or GPU hidden) joins as inference-only device 4. Run 5 rounds. Record in `scripts/flower_demo.md` the exact commands, the referee's seconds per round and peak memory. Time one scoring pass on the CPU laptop; expected: seconds, not minutes.
- [ ] **Step 8: Commit.** `git commit -am "feat: Flower app with engine parity; real CPU referee runbook"`

---

### Task 10: Pilot, gate verdict, Midway report

**Files:**
- Create: `scripts/pilot.py`, `docs/midway/report.md`
- Test: `tests/test_pilot.py`

**Interfaces:**
- Consumes: `run`, `worst_device_loss`, `paired_wins`.
- Produces:
  - `gate(results: dict[str, list[float]]) -> dict` where `results` maps arm name to worst-device loss per seed, returning `{"wins_vs_uniform": int, "wins_vs_trainers_only": int, "pass": bool}`; `pass` is true only if both win counts are ≥ 4.
  - `scripts/pilot.py`: for seeds `100..104` and arms `referee`, `uniform`, `referee_trainers_only`, runs the 8-node config (`n_trainers=4`, `n_infer_only=4`, other values from the tuned defaults), skips runs whose directory already has a complete `metrics.jsonl`, writes `runs/pilot/summary.json`, prints the per-seed table and `GATE: PASS` or `GATE: FAIL`. Refuses to run if any seed is in `0..9`.

- [ ] **Step 1: Write the failing tests**

```python
def test_gate_passes_at_four_of_five_in_both():
    r = {"referee": [1, 1, 1, 1, 9], "uniform": [2, 2, 2, 2, 2], "referee_trainers_only": [2, 2, 2, 2, 2]}
    assert gate(r) == {"wins_vs_uniform": 4, "wins_vs_trainers_only": 4, "pass": True}

def test_gate_fails_if_either_comparison_falls_short():
    r = {"referee": [1, 1, 1, 9, 9], "uniform": [2, 2, 2, 2, 2], "referee_trainers_only": [0, 2, 2, 2, 2]}
    assert gate(r)["pass"] is False

def test_ties_are_not_wins():
    r = {"referee": [2] * 5, "uniform": [2] * 5, "referee_trainers_only": [2] * 5}
    assert gate(r)["wins_vs_uniform"] == 0

def test_pilot_refuses_main_seeds():
    with pytest.raises(ValueError): check_seeds([5, 100])
```

- [ ] **Step 2: Run, expect failure.** `pytest tests/test_pilot.py -v`
- [ ] **Step 3: Implement `scripts/pilot.py`** (with `gate` and `check_seeds` importable).
- [ ] **Step 4: Run, expect pass.** Then `pytest -q` → whole suite PASS.
- [ ] **Step 5a: Stalling check on dev seeds (before the freeze).** Run the 8-node config for arms `referee` and `uniform` on seeds 200 and 201. From `audit.jsonl`, compute the share of rounds with `no_update` true. If it is above 30%, the one-standard-error cut is rejecting real gains because the scoring batch is too small: double `score_batch` (64 → 128 → 256) and rerun until it is under 30%. Forward passes are cheap, so this is the lever to use; do not change `se_cut`, `lam` or `tail_frac`, which the abstract fixed. Record the final `score_batch` and the no-update share in `docs/midway/notes.md`.

- [ ] **Step 5: Freeze before running.** Commit with the message `chore: freeze config and win rule before pilot`. No hyperparameter changes after this commit until the pilot finishes.
- [ ] **Step 6: Run the pilot.** `python scripts/pilot.py` (15 runs; spread across the RTX laptops and Colab/Kaggle by seed). Expected: a table and a `GATE:` line.
- [ ] **Step 7: Act on the verdict.** PASS → continue to the Phase 2 plan. FAIL → stop and tell the team; the spec's fallback (superquantile over trainers, referees kept for scoring and audit, §5.2 dropped) is planned in Phase 2. Either way, do not rerun the pilot with changed settings.
- [ ] **Step 8: Write `docs/midway/report.md`,** one page: what was promised; what is built (5-node demo in Flower, curves figure); pilot table and verdict; agreement-check and memory numbers; revised dates from the spec's §6; the weak-device proposal named as a stretch; HO-FL baseline status. The team leader submits it once, by 1 Dec.
- [ ] **Step 9: Commit.** `git commit -am "feat: pilot script, gate verdict, midway report draft"`

---

## Suggested split across three people

Tasks 1–2 first, together (half a day). Then in parallel: **simulation owner** Tasks 3, 4, 7, 9; **mixing owner** Tasks 5, 6; **evaluation owner** Tasks 8, 10. Task 7 needs 3–6; Tasks 8–10 need 7.

| Dates | Tasks |
|---|---|
| 21–22 Nov | 1, 2 |
| 22–24 Nov | 3, 4, 5, 6 |
| 24–25 Nov | 7, 8 |
| 25–26 Nov | 9, pilot freeze |
| 26–28 Nov | 10 (pilot runs) |
| 29 Nov–1 Dec | Midway report; Phase 2 plan |
