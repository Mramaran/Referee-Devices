# Finals Dashboard Redesign and Scripted Dropout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a scripted device outage to the simulation (`--drop`), record two demo runs with it, and rebuild the demo dashboard in the deck's palette with a guided 6-beat demo mode and an evidence view.

**Architecture:** The outage is a validated `RunConfig` string parsed into a per-round set of absent devices; `run_round` skips their proposal and score row (the mix already handles `None` rows). The dashboard stays one stdlib server (`scripts/dashboard.py`) plus one self-contained page (`scripts/dashboard.html`); a new read-only `/api/summary` endpoint feeds the evidence view, drawn as inline SVG.

**Tech Stack:** Python 3.11, PyTorch, pytest (tiny model fixture `tiny_factory`), stdlib `http.server`, vanilla HTML/CSS/JS with inline SVG. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-11-dashboard-redesign-design.md`

## Global Constraints

- With `drop=""` a run is byte-identical to today: `config.json` omits `drop` when it is `""` (as `mu` when 0), and the outage draws no random numbers. `tests/test_golden.py` must still pass.
- `--drop` format: comma-separated `DEVICE:FIRST-LAST` or `DEVICE:ROUND`, devices numbered 1..N as on the dashboard, rounds inclusive.
- Validation: device in 1..N; 2 <= FIRST <= LAST <= `rounds`; no round with zero trainers present. Errors are `ValueError` whose message contains the offending entry.
- Palette (exact): bg `#F8FAFC`, ink `#0F172A`, navy `#1E3A5F`, slate `#475569`, border `#CBD5E1`, panel `#E9EEF5`, grey `#94A3B8`, gold `#A16207`, amber `#D97706`, red `#B42318` / `#FDF1F0`. Trainers navy, referees amber, helps muted teal-green, hurts red.
- Fonts: `"IBM Plex Sans", system-ui, sans-serif`; headings `"IBM Plex Serif", Georgia, serif`; numbers `"IBM Plex Mono", ui-monospace, monospace`. No web fonts, no CDN, no network at all.
- Every number on screen comes from run files or `docs/midway/main_summary.json`, `docs/midway/extra_summary.json`, `docs/pitch/deck_numbers.json`.
- Copy rules: never imply ours beats FedAvg on worst-device loss; beat 3 headline "The 60% device earns its weight, in the open"; beat 4 label "One demo seed; the 10-seed comparison is in Evidence"; beat 5 headline "A training site drops out, and training stays stable".
- Bank story (`story=bank`) relabels every mode; plain and bank texts live in the page's `TEXT` table.
- Demo runs: seed 201, `--n-trainers 4 --n-infer-only 4 --rounds 15 --score-batch 256 --drop 3:6-9`, arms `superquantile_referee` (`demo_drop`) and `fedavg` (`demo_drop_fedavg`).

## Review Focus

- A run with no outage opened in Guided mode: beat 5 says plainly "This run has no outage" and the other beats work (Task 7, step 6).
- A run still in progress, or shorter than a beat needs (for example 3 rounds, outage not reached): beats show the latest available round, never a blank or a JS error (Task 7, step 6).
- Overlapping or repeated `--drop` entries for one device (`3:6-9,3:8-10`) merge into one outage rather than erroring (Task 1, `test_parse_drop_merges_overlaps`).
- Summary files missing (a stripped checkout): `/api/summary` answers 404 with a message and the Evidence view shows it instead of empty charts (Task 4 test; Task 6 step 5).
- An absent trainer in the score table keeps its column, shown "offline" with weight 0, so columns never shift between rounds (Task 2 audit test; Task 5 step 4).

---

### Task 1: The `drop` setting

**Files:**
- Modify: `referee/config.py` (new field, `parse_drop`, `absent`, `as_dict`)
- Test: `tests/test_config.py`, `tests/test_engine.py` (the `run.py` flag)

**Interfaces:**
- Produces: `RunConfig.drop: str = ""`; `parse_drop(s: str, n_devices: int, n_trainers: int, rounds: int) -> dict[int, frozenset[int]]` (round -> 0-based absent devices, only rounds with someone absent); `RunConfig.absent(r: int) -> frozenset[int]` (empty when nobody is absent).

- [ ] **Step 1: Write the failing tests** in `tests/test_config.py`

```python
import re
from referee.config import RunConfig, parse_drop

def test_parse_drop_ranges_and_single_rounds():
    assert parse_drop("3:6-9", 8, 4, 15) == {r: frozenset({2}) for r in (6, 7, 8, 9)}
    assert parse_drop("6:9, 3:6-7", 8, 4, 15) == {6: frozenset({2}), 7: frozenset({2}), 9: frozenset({5})}
    assert parse_drop("", 8, 4, 15) == {}

def test_parse_drop_merges_overlaps():
    assert parse_drop("3:6-9,3:8-10", 8, 4, 15) == {r: frozenset({2}) for r in range(6, 11)}

@pytest.mark.parametrize("bad", ["9:3-4", "0:3-4", "3:1-4", "3:5-4", "3:14-16", "3", "x:2-3", "3:2-"])
def test_parse_drop_rejects(bad):
    with pytest.raises(ValueError, match=re.escape(bad)):
        parse_drop(bad, 8, 4, 15)

def test_parse_drop_needs_a_trainer_every_round():
    with pytest.raises(ValueError, match="no trainer"):
        parse_drop("1:5,2:5,3:5,4:5", 8, 4, 15)

def test_config_drop_omitted_when_empty_and_absent_lookup(tmp_path):
    import json
    RunConfig(name="t", seed=0).to_json(tmp_path / "a.json")
    assert "drop" not in json.loads((tmp_path / "a.json").read_text())
    c = RunConfig(name="t", seed=0, n_trainers=4, n_infer_only=4, rounds=15, drop="3:6-9")
    c.to_json(tmp_path / "b.json")
    assert RunConfig.from_json(tmp_path / "b.json") == c
    assert c.absent(6) == frozenset({2}) and c.absent(5) == frozenset()
    with pytest.raises(ValueError):
        RunConfig(name="t", seed=0, n_trainers=4, n_infer_only=4, rounds=15, drop="9:6-9")
```

And in `tests/test_engine.py`:

```python
def test_run_script_drop_flag(tmp_path):
    mod = _load_script("run")
    cfg = mod.parse_config(["--name", "x", "--seed", "200", "--n-trainers", "4", "--n-infer-only", "4",
                            "--rounds", "15", "--drop", "3:6-9"])
    assert cfg.drop == "3:6-9" and cfg.absent(7) == frozenset({2})
```

- [ ] **Step 2: Run them to see them fail**

Run: `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest tests/test_config.py tests/test_engine.py::test_run_script_drop_flag -q`
Expected: FAIL (`ImportError: cannot import name 'parse_drop'`).

- [ ] **Step 3: Implement** in `referee/config.py`: module-level `parse_drop` (strip spaces, split on commas, each entry `D:A` or `D:A-B`, union per round, every rule in Global Constraints with the entry in the message; then per round require at least one trainer present, message containing "no trainer"); field `drop: str = ""` after `mu`; validate in `__post_init__` and keep the parsed map out of equality and `asdict` (for example a `dataclasses.field(init=False, repr=False, compare=False)` attribute, or parse lazily in `absent`); `absent(r)` returns the set or `frozenset()`; `as_dict` deletes `drop` when `""`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest tests/test_config.py tests/test_engine.py::test_run_script_drop_flag -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add referee/config.py tests/test_config.py tests/test_engine.py
git commit -m "feat: --drop setting for a scripted device outage"
```

### Task 2: The engine honours the outage

**Files:**
- Modify: `referee/engine.py` (`run_round`, steps 2, 4 and 9)
- Test: `tests/test_engine.py`

**Interfaces:**
- Consumes: `RunConfig.absent(r) -> frozenset[int]` (Task 1).
- Produces: audit records whose `present[i]` is false and whose `owner` excludes `i` exactly in the scheduled rounds; `verify[i]` is NaN (written as null) for an absent device.

- [ ] **Step 1: Write the failing tests** in `tests/test_engine.py`

```python
def _cfg(tmp_path, **kw):
    return RunConfig(name=kw.pop("name", "d"), seed=100, rounds=5, n_trainers=2, n_infer_only=2,
                     infer_quant="fp32", out_dir=str(tmp_path), **kw)

def test_absent_trainer_does_not_propose_or_score(tmp_path, tiny_factory):
    d = run(_cfg(tmp_path, arm="superquantile_referee", drop="2:3-4"), tiny_factory)
    for rec in read_audit(d / "audit.jsonl"):
        off = rec["round"] in (3, 4)
        assert (1 not in rec["owner"]) == off
        assert rec["present"] == [True, not off, True, True]
    assert json.loads((d / "config.json").read_text())["drop"] == "2:3-4"

def test_absent_referee_row_is_none_and_run_continues(tmp_path, tiny_factory):
    d = run(_cfg(tmp_path, arm="referee", drop="4:2-3"), tiny_factory)
    assert [r["present"][3] for r in read_audit(d / "audit.jsonl")] == [True, False, False, True, True]
    assert len(open(d / "metrics.jsonl").read().splitlines()) == 6

def test_outage_leaves_round_draws_and_earlier_rounds_unchanged(tmp_path, tiny_factory, monkeypatch):
    import referee.engine as eng
    seen, real = {}, eng.draw_round
    def spy(rng, cfg, n_val, n_train):
        out = real(rng, cfg, n_val, n_train)
        seen.setdefault(cfg.name, []).append([v.tolist() for v in out[0]])
        return out
    monkeypatch.setattr(eng, "draw_round", spy)
    a = run(_cfg(tmp_path, name="a", arm="fedavg"), tiny_factory)
    b = run(_cfg(tmp_path, name="b", arm="fedavg", drop="2:4-5"), tiny_factory)
    assert seen["a"] == seen["b"]
    load = lambda d: [json.loads(l)["test_loss"] for l in open(d / "metrics.jsonl")]
    assert load(a)[:4] == load(b)[:4] and load(a)[4] != load(b)[4]
```

- [ ] **Step 2: Run them to see them fail**

Run: `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest tests/test_engine.py -k "absent or outage" -q`
Expected: FAIL (every device is still present).

- [ ] **Step 3: Implement** in `run_round`: `off = cfg.absent(r)` right after `draw_round` (draws stay for every device); step 2 skips trainers with `d.idx in off`; step 4 sets `rows[i] = None` for `i in off` instead of calling `device_score`; the round-1 reference loop skips `None` rows; step 9 gives `None` rows `verify_gain(None, None)` (NaN) instead of evaluating `device_loss_at`. Nothing else changes: `server_mix` already records `present` and fills absent rows.

- [ ] **Step 4: Run the whole suite**

Run: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pytest -q`
Expected: all pass, including `tests/test_golden.py` and `tests/test_flower_parity.py` (about 422 passed, 1 skipped).

- [ ] **Step 5: Commit**

```bash
git add referee/engine.py tests/test_engine.py
git commit -m "feat: scripted outage in the simulation round (absent devices skip propose and score)"
```

### Task 3: Record the demo runs

**Files:**
- Create: `runs/demo_drop/`, `runs/demo_drop_fedavg/` (git-ignored run folders), each with `provenance.txt`

**Interfaces:**
- Consumes: `--drop` (Tasks 1-2), committed.
- Produces: two finished run folders that Guided mode defaults to (Task 7).

- [ ] **Step 1: Check the tree is clean and note the commit**

Run: `git status --porcelain -- referee scripts && git rev-parse HEAD`
Expected: no output from the first command; a hash that contains Tasks 1-2.

- [ ] **Step 2: Run both demo runs on the GPU (about 10 minutes each)**

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name demo_drop --seed 201 --arm superquantile_referee --n-trainers 4 --n-infer-only 4 --rounds 15 --score-batch 256 --drop 3:6-9
```
```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name demo_drop_fedavg --seed 201 --arm fedavg --n-trainers 4 --n-infer-only 4 --rounds 15 --score-batch 256 --drop 3:6-9
```
Expected: both folders contain `run_summary.json`; `audit.jsonl` has `present[2] == false` for rounds 6-9 only.

- [ ] **Step 3: Write `provenance.txt` in each folder**: commit hash, `git status --porcelain` output (empty), the exact command, GPU name (`nvidia-smi --query-gpu=name --format=csv,noheader`), date.

- [ ] **Step 4: Look at the outage** with `.venv/bin/python scripts/plot_curves.py runs/demo_drop`. If rounds 6-9 show nothing readable, rerun both with another trainer (not device 1) or other rounds, record why in `provenance.txt`, keep seed 201.

### Task 4: `/api/summary` endpoint

**Files:**
- Modify: `scripts/dashboard.py`
- Test: `tests/test_dashboard.py`

**Interfaces:**
- Produces: `GET /api/summary` -> `{"main": <main_summary.json>, "extra": <extra_summary.json>, "share": <deck_numbers.json "big_device_share">}`; 404 JSON `{"error": "missing <path>"}` when a file is missing. Paths fixed in a module constant `SUMMARY_FILES: dict[str, Path]`; no query parameters. `load_summary() -> dict`.

- [ ] **Step 1: Write the failing tests** in `tests/test_dashboard.py`, reusing the server set-up of `test_server_endpoints`: `test_summary_endpoint_serves_committed_files` (status 200; `body["main"]["wins"]["superquantile"] == 7`; `round(body["share"]["superquantile_referee"], 3) == 0.823`) and `test_summary_endpoint_missing_file_is_404` (monkeypatch `db.SUMMARY_FILES["main"]` to `tmp_path / "nope.json"`; status 404; `"missing" in body["error"]`). Also `test_load_state_keeps_absent_device`: build a run with `_run`, rewrite one round's mix line with `"present": [True, False, True, True]` and `"owner": [0]`, `"w": [1.0]`; assert `load_state(d)["rounds"][that_round]["mix"]["present"] == [True, False, True, True]` and `["owner"] == [0]` (this one passes already; it pins the contract the page relies on).

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest tests/test_dashboard.py -k "summary or absent" -q`
Expected: FAIL (the route answers "not found").

- [ ] **Step 3: Implement** `load_summary()` and the route in `do_GET`; a missing file raises `FileNotFoundError(f"missing {path}")`, which the existing handler turns into 404.

- [ ] **Step 4: Run the dashboard tests**

Run: `.venv/bin/python -m pytest tests/test_dashboard.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/dashboard.py tests/test_dashboard.py
git commit -m "feat(dashboard): /api/summary for the evidence view"
```

### Task 5: Palette A, mode switch and Explore restyle

**Files:**
- Modify: `scripts/dashboard.html` (CSS variables, header, Explore view)

**Interfaces:**
- Produces: header mode switch with ids `modeGuided`, `modeExplore`, `modeEvidence`; sections `#guided`, `#live` (Explore, existing), `#evidence` (replaces `#results`); URL parameter `mode=guided|explore|evidence` (default `explore`); JS helper `isOffline(round, i) -> boolean` (true when that round's `mix.present[i] === false`), used by Explore and Guided.

- [ ] **Step 1: Replace the `:root` variables** with the palette in Global Constraints (`--trainer` navy, `--referee` amber, `--good #0F766E` / `--good-bg #DCEFEA`, `--bad` red / `--bad-bg #FBE3E0`) and the font stacks; numbers use the mono stack.
- [ ] **Step 2: Header**: serif title, the three-way mode switch (replacing Live run / 10-seed results), keep the run, compare and Bank story controls; `mode` read from and written to the URL like `run`.
- [ ] **Step 3: Offline devices in Explore**: an offline device's card is greyed with `TEXT.absent`; an offline trainer keeps its score-table column with "offline" in every cell and weight 0; an offline device's row reads "offline" across.
- [ ] **Step 4: Check in the browser** (`preview_start` name `dashboard`): `?run=demo_drop&mode=explore`, round 7: device 3 greyed, its column offline with 0%; round 10: back. No console errors (`read_console_messages`).
- [ ] **Step 5: Run the dashboard tests and commit**

Run: `.venv/bin/python -m pytest tests/test_dashboard.py -q` (pass), then:
```bash
git add scripts/dashboard.html
git commit -m "feat(dashboard): deck palette, mode switch, offline devices in Explore"
```

### Task 6: Evidence view

**Files:**
- Modify: `scripts/dashboard.html` (`#evidence` section, SVG helpers)

**Interfaces:**
- Consumes: `/api/summary` (Task 4).
- Produces: `renderEvidence(summary, target)`; pure helpers `svgDots(groups, opts) -> string`, `svgBars(values, opts) -> string`.

- [ ] **Step 1: Worst-device loss by method**: deck order (ours, FedAvg, uniform, ours without weak devices, textbook superquantile); 10 seed dots from `main.worst[arm]`, mean bar and value, ours amber, others grey; caption says FedAvg has the lowest mean, with both means from the file.
- [ ] **Step 2: Paired table**: the 8 rows of deck slide 10 (labels and order copied from `docs/pitch/build_pitch_deck.py` `s_paired`, with a comment naming it), values from `main.wins/mean_reduction/bootstrap_ci_95` and `extra.b_vs`; superquantile row highlighted; the "not corrected for 8 comparisons" note.
- [ ] **Step 3: 60% device weight**: bars from `share` in the deck's order, equal-share 25% line, and the line "It earns weight only when the other devices measure that it helps them."
- [ ] **Step 4: Round 1 claim box**: "not met" (wins vs uniform and vs ours-without-weak-devices, from the file) and "met" (accuracy within 1 point), red left bar.
- [ ] **Step 5: Check in the browser and commit**: `?mode=evidence` shows 7 of 10 and 82%; every number equals deck slides 9-11 (`docs/pitch/pitch_deck.pdf`); with `SUMMARY_FILES` pointed at a missing file (temporary edit, reverted) the view shows the error text. Then:
```bash
git add scripts/dashboard.html
git commit -m "feat(dashboard): evidence view from the committed summaries"
```

### Task 7: Guided demo mode

**Files:**
- Modify: `scripts/dashboard.html` (`#guided` section, beat renderers, `TEXT` entries)

**Interfaces:**
- Consumes: state from `/api/state`, `isOffline` (Task 5), `renderEvidence` (Task 6).
- Produces: `renderBeat(n)` for n = 1..6; URL `beat=1..6`; keys Space/→ next, ← back, 1-6 jump, Esc to Explore.

- [ ] **Step 1: Frame**: step bar `1 Setup · 2 Judge · 3 Mix · 4 Converge · 5 Dropout · 6 Evidence`, serif headline, one caption, one amber "What to see" callout, type sized for 1080p from the back of a room. Guided defaults to `run=demo_drop`, `compare=demo_drop_fedavg` when both appear in `/api/runs`.
- [ ] **Step 2: Beats 1-4** per the spec table: 1 devices with roles and data share at round 0; 2 the score table at the latest round, referee rows emphasised; 3 stacked weight per trainer over all rounds, device 1 highlighted; 4 every device's accuracy over rounds plus worst-off loss with the compare run dashed and the one-seed label. Each uses the latest available round when the run is shorter or unfinished.
- [ ] **Step 3: Beat 5**: the first round with any `present` false; the offline trainer greyed in cards and as an offline column with weight 0; worst-off loss curve with the outage rounds shaded; ↑/↓ inside the beat step through the outage rounds. Without an outage: headline "This run has no outage" and a hint to open `demo_drop`.
- [ ] **Step 4: Beat 6** renders `renderEvidence` inline with a link to `mode=evidence`.
- [ ] **Step 5: Texts**: every beat's headline, caption and callout in both `TEXT.plain` and `TEXT.bank` (bank beat 5: "A regional hub loses its connection, and training stays stable").
- [ ] **Step 6: Check in the browser** at 1920x1080 (`resize_window`): beats 1-6 on `demo_drop`, then with `story=bank`; Guided on `extra/sb64_s1` (beat 5 no-outage message) and on a 3-round run such as `cpu_check` (latest round shown); keys work; no console errors; screenshot each beat.
- [ ] **Step 7: Run the full suite and commit**

Run: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pytest -q` (all pass), then:
```bash
git add scripts/dashboard.html
git commit -m "feat(dashboard): guided 6-beat demo mode"
```

### Task 8: Docs and the deck screenshot

**Files:**
- Modify: `docs/QUICKSTART.md` (Step 6), `docs/SETUP.md` (6.4), `docs/pitch/dashboard_bank_story.png`, `docs/pitch/pitch_deck.pdf`, `docs/pitch/build_pitch_deck.py` (slide 12 bullets only if the demo flow changed)

- [ ] **Step 1: Docs**: the three modes, the `?mode=guided&story=bank` link, the demo-run commands from Task 3, and that a CPU laptop replays copied `demo_drop*` folders.
- [ ] **Step 2: Screenshot**: Guided beat 2 with `story=bank` at 1920x1080 saved over `docs/pitch/dashboard_bank_story.png`; rebuild with `.venv/bin/python docs/pitch/build_pitch_deck.py`; slide 12 renders without overlap.
- [ ] **Step 3: Commit**

```bash
git add docs/QUICKSTART.md docs/SETUP.md docs/pitch/
git commit -m "docs: dashboard modes, demo runs, new deck screenshot"
```
