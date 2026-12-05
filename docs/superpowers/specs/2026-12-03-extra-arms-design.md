# Extra arms: scoring-batch ablation, vote referee, FedMGDA+ and FedProx-LoRA: design

Date: 3 Dec 2026 · Team Ember Syndicate (TM-23743020186)

Builds on [the superquantile fallback design](2026-12-02-superquantile-fallback-design.md)
and the main experiment recorded in `docs/midway/notes.md`. Branch `extra-arms`, cut from
`main` at `faf09b8`.

## 1. Intent and why

The Round 1 abstract promised baselines and ablations that the main experiment (seeds 0-9,
50 runs, commit `8fb6017`) did not include. Four of them can be built and run before the
finals on 15 Dec:

| Label | What it is | Kind |
|---|---|---|
| `sb64` | B (`superquantile_referee`) with `score_batch` 64 instead of 256 | ablation of B |
| `vote_referee` | referees only vote yes/no on each proposal (BaFFLe-style) | ablation of B |
| `fedmgda` | min-norm convex combination of the trainers' updates (FedMGDA+, simple version) | baseline |
| `fedprox` | FedAvg with a proximal term in local training (FedProx-LoRA) | baseline |

They are run on main seeds 0-9 and reported beside the published 50 runs. The pilot gate
failed, so nothing here is a claim: every number is reported as it comes out.

## 2. Goals, non-goals, anti-goals

**Goals**

1. Four new sets of 10 runs on seeds 0-9, comparable with the published B and `fedavg` runs.
2. Every setting, rule and comparison written down and committed before any main-seed run.
3. Evidence that the existing arms behave exactly as they did at `8fb6017`.
4. Runs started by the night of 5 Dec.

**Non-goals**

- The zeroth-order baseline (HO-FL), the server-held validation set, the dropout sweep.
- The oracle-gradient version of FedMGDA+ promised in Round 1.
- A Flower run of any new arm. The Flower demo and `referee/flower_app/` are not edited.
- Rerunning or re-summarising the published 50 runs with different settings.

**Anti-goals** (these would make the work a failure even if it runs)

- Any change to what an existing arm computes.
- Anything tuned on main seeds 0-9, or any rule chosen after seeing a main-seed result.
- A new pass/fail claim.
- Two different sets of numbers for B in the write-up.

## 3. Constraints

- Two RTX 4060 laptops (8 GB). Seeds 0-4 were run on the teammate's machine (host `NIRMAL`),
  seeds 5-9 on this one. Each seed stays on its original machine. (Amended 4 Dec: seeds 5-9's
  new runs also run on the teammate's machine; see `docs/midway/notes.md`.)
- A run takes about 20 min here and up to 33 min on the teammate's machine.
- Fixed settings, as in the main experiment: 4 trainers + 4 inference-only, 30 rounds,
  lr 1e-4, score_batch 256, 4-bit referees, lam 1, tail_frac 0.25, se_cut 1.
- Seeds: dev 200-201 for tuning only, pilot 100-104 used up, main 0-9.
- Measure: worst-device test loss over all 8 devices, mean of the last 3 rounds; paired by
  seed; a win is strictly lower; 95% bootstrap interval. Accuracy gap to `fedavg` in points.

## 4. What was found while designing

These facts shaped the decisions below.

1. **`score_batch` 256 is already the whole validation set for most devices.** The scoring
   batch is `min(score_batch, validation rows)`. Device 0 has 1800 validation rows on every
   seed; the other seven have 10 to 406, mostly under 256 (seed 0: 81, 217, 123, 51, 406,
   46, 275). So 128 would change nothing for about half the devices.
2. **`score_batch` sets three things.** The per-round scoring batch, the fixed monitor batch
   (`engine.monitor_idx`, from which excess is computed), and the round's random draws
   (`engine.draw_round` draws scoring rows before training rows, so training batches shift).
   It also sets the chunk size of test evaluation, which does not change the per-example
   losses beyond float noise.
3. **The proximal pull is inert at small `mu`.** Measured on dev seed 200 (rounds 1, 5, 15,
   all four trainers, throwaway script, not kept), with the term `(mu/2)·‖B − B_global‖²`:

   | mu | Change in the local update vs no pull | Update length kept |
   |---|---|---|
   | 0.001 | 0.06% to 0.4% | 99.8% to 100% |
   | 0.01 | 0.5% to 3.6% | 98.6% to 99.8% |
   | 0.1 | 5% to 23% | 89% to 98% |
   | 1.0 | 31% to 66% | 65% to 88% |
   | 10 | 63% to 89% | 36% to 67% |

4. **Old `config.json` files have no `mu` key.** The scripts compare a run's `config.json`
   with the expected config key by key (`pilot.diff_keys`), so a new always-written field
   would make the published 50 runs look changed.
5. **No evidence that GPU runs repeat bit for bit.** `scripts/flower_demo.md` says "up to
   GPU nondeterminism". No two stored runs share a config.

## 5. Approaches

Three ways to make the new arms comparable with the published runs were considered.

| Approach | Cost | Trade-off |
|---|---|---|
| A. Rerun B and `fedavg` on the new commit for all ten seeds | 20 extra runs (about 3.3 GPU-hours here, up to 5.5 on the teammate's machine) | Same commit for everything, but if runs do not repeat bit for bit there are two sets of B numbers |
| B. Compare across commits with a golden test, a canary rerun and summary checks | 4 extra runs | Old numbers stay the only B numbers; relies on the guards |
| C. Compare across commits with a text diff guard only | 0 extra runs | Cannot work: `arms.py`, `config.py`, `propose.py`, `engine.py` all gain lines |

**Chosen: B** (team leader, 3 Dec). The canary also measures the rerun noise of the
hardware, which the write-up needs whichever approach is used.

For the script, extending `scripts/main_experiment.py` was rejected in favour of a new
`scripts/extra_experiment.py`: the main script is the record of how the published runs were
made and its summary is built around its five arms.

## 6. Design

### 6.1 `sb64`: smaller scoring batch

- Arm `superquantile_referee` with `score_batch=64`; every other setting as B. No code change
  to the engine; only the run script sets it.
- Value 64 only (the `RunConfig` default, and the largest contrast available given finding 1).
- Declared limits: the monitor batch is also 64; training batches differ from B's run of the
  same seed. Pairing by seed is kept because the data split, the model initialisation and
  the test sets are identical per seed.
- Declared limit: the agreement check between 4-bit and full-precision scores was run at
  score_batch 128 (`runs/agreement_sb128.log`; the pilot then used 256). There is no
  agreement record at 64, and `sb64` is not gated on one. Its result therefore includes any
  extra disagreement of 4-bit scores at the smaller batch; that is part of what the ablation
  measures, and it is stated with the result. (Author's call, see §9.)

### 6.2 `vote_referee`: accept/reject-only referees

New arm name `vote_referee`. It reads the same score table as B (all 8 rows) and ignores
excess.

- **Vote.** Referee i votes yes on proposal k when `gains[i,k] − se_cut·se[i,k] > 0`.
- **Voters for proposal k.** Every row that is present, has an all-finite `gains` and `se`
  row (the same drop rule as the LP), and is not proposal k's owner. With `owner=None` (unit
  tests) no row is excluded. A harm-sentinel gain (−1000, se 0) is finite and votes no.
- **Accepted.** `2·yes_k > voters_k`. A proposal with no voters is not accepted.
- **Weights.** Equal over accepted proposals, summing to 1, applied to median-rescaled deltas.
- **None accepted.** Forced full step: the proposals with the highest yes count share the
  weight equally (all proposals when every count is 0). `forced` is true and the note says
  "none accepted; top-voted".

Example, 7 voters each: yes counts `[5, 2, 4, 1]` give `w = [0.5, 0, 0.5, 0]`. Counts
`[3, 2, 3, 1]` accept nothing and give `[0.5, 0, 0.5, 0]` with `forced` true.

Why forced: B always takes a full step, so the only difference from B is yes/no instead of
magnitude. The BaFFLe-faithful "no update" was rejected because the original referee stalled
in 22 to 28 of 30 pilot rounds, and a stalled arm says little about B.

### 6.3 `fedmgda`: FedMGDA+, simple version

New arm name `fedmgda`.

- Deltas are median-rescaled (`propose.rescale_to_median`). FedMGDA+ normalises client
  updates; a common norm gives the same weights.
- Weights: `w = argmin ‖Σ_k w_k d_k‖²` over `w ≥ 0, Σw = 1`, computed from the Gram matrix
  `G[j,k] = d_j·d_k` in float64.
- Solver: exact by enumerating supports. For each non-empty subset S of the proposals, solve
  the equality-constrained problem on S (KKT system, least squares if singular); keep the
  candidates with all weights ≥ 0 and take the one with the lowest `wᵀGw`. Ties go to the
  first subset in a fixed enumeration order. At most 15 subsets for 4 proposals.
- Update: `Σ_k w_k d_k` where `d_k` are the median-rescaled deltas (not the raw ones), and
  the sum is applied as it is, with no renormalisation of its length. This is FedMGDA+ with
  server step size 1, not tuned.
- Dropped from the paper: the constraint keeping `w` within ε of the FedAvg weights.
- A zero-length delta gets weight 0 while any non-zero delta exists (otherwise the minimum is
  trivially that delta); if all are zero the weights are even. (Builder's call, see §9.)

**Declared limit.** This is not "FedMGDA+ (oracle gradients)" as promised in Round 1. That
version would use true gradients of all 8 devices' objectives. This one uses only the 4
trainers' local updates, so the inference-only devices' objectives do not enter the weights.

### 6.4 `fedprox`: FedProx-LoRA

New arm name `fedprox`; new setting `RunConfig.mu` (float, default 0.0).

- Local loss: `mean label loss + (mu/2)·‖B − B_global‖²` over the trained `lora_B`
  parameters, inside `propose.train_proposal(..., mu=0.0)`. Optimiser unchanged (AdamW,
  lr 1e-4, its default weight decay).
- With `mu == 0` the term is skipped, not added as zero, so every existing arm runs the same
  statements as today.
- Aggregation is the `fedavg` branch: raw deltas weighted by example counts.
- `RunConfig` refuses `mu > 0` unless `arm == "fedprox"`, and refuses `fedprox` with
  `mu ≤ 0` or non-finite `mu`.
- `engine.device_propose` passes `cfg.mu`. The Flower client calls `device_propose`, so it
  would get the term with no edit; its config keeps `mu = 0`.
- **`mu` is not written to `config.json` when it is 0**, and `pilot.diff_keys` treats an
  absent `mu` as 0, so old arms' configs are identical to what `8fb6017` wrote and
  `main_experiment.py --summarize-only` still accepts the published runs. An old config
  without `mu` loads with `mu = 0`. (Builder's call, see §9. Amended 3 Dec while planning:
  the comparison is made tolerant in `diff_keys` rather than in `cfg_dict`, because the
  existing tests write configs that include every field.)

**Dev grid.** `mu ∈ {0.01, 0.1, 1.0}` on dev seeds 200 and 201, main settings otherwise:
6 runs on the teammate's machine. (Amended 3 Dec, before any run: moved from this machine to
balance the run counts; dev seeds have no published runs, so no machine check applies.)

**Picking rule, fixed here.** The `mu` with the lowest worst-device test loss (mean of the
last 3 rounds) averaged over the two dev seeds. A tie goes to the smaller `mu`. The chosen
value is used on seeds 0-9 whatever it looks like against `fedavg`. If a dev run is missing
or has a non-finite loss, no `mu` is chosen and the script stops.

### 6.5 Code changes by file

| File | Change |
|---|---|
| `referee/config.py` | `ARMS` gains `vote_referee`, `fedmgda`, `fedprox`. `LP_ARMS` unchanged. `RunConfig.mu` with the checks and the `config.json` rule above |
| `referee/mix.py` | `vote_weights(gains, se, se_cut, present, owners)` and `min_norm_weights(gram)`, both pure. `MixResult` gains `extra: dict \| None = None` |
| `referee/arms.py` | three new branches in `aggregate()`; `fedprox` shares the `fedavg` branch |
| `referee/propose.py` | `train_proposal(..., mu=0.0)` |
| `referee/engine.py` | `device_propose` passes `cfg.mu`; `server_mix` passes `mix.extra` to the audit record |
| `referee/audit.py` | `recompute_w` handles `vote_referee` and `fedmgda` |
| `scripts/pilot.py` | `diff_keys` treats an absent `mu` as 0 |
| `scripts/extra_experiment.py` | new (§6.7) |
| `scripts/plot_extra.py` | new (§6.9) |
| `referee/flower_app/*`, `scripts/main_experiment.py`, `scripts/plot_main.py` | not edited |

### 6.6 Audit log

Every arm's record already has `w`, `share`, `owner` and `own_weight`, so the proposer-share
figure needs nothing new. Extra keys are written only by the new arms; existing arms' records
keep exactly today's keys.

| Arm | Extra keys per round | Replay (`audit.recompute_w`) |
|---|---|---|
| `vote_referee` | `votes_yes` (K ints), `voters` (K ints), `accepted` (K bools), `forced` (bool) | from logged `gains`, `se`, `present`, `owner` |
| `fedmgda` | `gram` (K×K), `update_norm`, `median_norm` | from `gram` |
| `fedprox` | `mu` | not needed (FedAvg weights) |
| `sb64` | none | as B today |

For the non-LP new arms `predicted`, `objective`, `used_rows` and `loo` are placeholders, as
for `fedavg` and `uniform` today.

### 6.7 `scripts/extra_experiment.py`

Reuses the helpers of `scripts/pilot.py` and the config and constants of
`scripts/main_experiment.py` by importing them, as `main_experiment.py` does with `pilot.py`.

**Modes**

- `--dev-grid`: the six FedProx runs into `runs/extra_dev/fedprox_mu<mu>_s<seed>/`, then
  `runs/extra_dev/summary.json` with every run's worst-device loss, the chosen `mu` and the
  commit. The team leader copies it to `docs/midway/fedprox_mu.json` and commits it.
- `--seeds 5,6,7,8,9`: for this machine's canary seed if it is in the list (seed 5 here,
  seed 0 on the teammate's), first `runs/extra/canary_superquantile_referee_s<seed>/` and
  `runs/extra/canary_fedavg_s<seed>/`. Then, seed by seed,
  `runs/extra/<label>_s<seed>/` for `sb64`, `vote_referee`, `fedmgda`, `fedprox`.
- `--summarize-only`: the summary below.

`runs/main/` is only read.

**Configs.** Each is `main_experiment.main_config` with these differences only: `sb64` sets
`score_batch=64` (arm B); `vote_referee` and `fedmgda` set the arm; `fedprox` sets the arm
and `mu` from `docs/midway/fedprox_mu.json`; a canary changes nothing but the name.

**Resume.** A complete run (31 metrics rows) is skipped. An interrupted run restarts from
round 0. An existing folder whose `config.json` differs from the declared config is refused.

**Refusals before any run**

- Uncommitted changes in `referee/` (except `referee/flower_app/`),
  `scripts/extra_experiment.py`, `scripts/main_experiment.py`, `scripts/pilot.py`,
  `pyproject.toml`, `requirements.lock.txt` or `docs/midway/fedprox_mu.json`.
- Main-seed mode without `docs/midway/fedprox_mu.json`, or with a `mu` in it that is not one
  of the grid values.
- A seed outside 0-9, or listed twice. Dev-grid mode takes no seeds argument.
- A seed whose five `runs/main/<arm>_s<seed>/` folders are not complete on this machine, or
  whose stored provenance differs from this machine now in hostname, GPU or the library
  versions in `pilot.HARDWARE_KEYS`.

**Refusals at summary**

- Any of the 40 new runs or 4 canary runs missing or incomplete.
- Published runs not all at `8fb6017`; the 10 runs of one new arm not all at one commit (the
  two canaries of a machine count as one group); any run from a dirty tree. Different arms
  may be at different commits only through the redo rule below.
- A new run's `data.json` differing from the published B run of its seed in
  `pilot.DATA_KEYS`.
- A new run's hostname, GPU or library versions differing from the published B run of its
  seed. There is no override.
- A missing test loss in any round of any device. (A non-finite one is handled by the rule
  below, not refused.)

**When something goes wrong after main-seed results exist** (team leader, 3 Dec; declared
before the runs)

- Crash or interruption: the run restarts from round 0 on the same commit.
- A bug found in a new arm after any of its main-seed runs finished: fix it and redo all 10
  runs of that arm only, at the new commit. `--redo-arm <label>` moves that arm's folders to
  `runs/extra_void/<label>_s<seed>__<old commit>/` (never deleted) and reruns them; it
  refuses unless the golden trace of the six existing arms, recorded on the same machine at
  `8fb6017` (temporary worktree) and at the new commit, is identical. (Amended 3 Dec, before
  any run: the stored fixture's 1e-6 tolerance is too tight for another CPU, measured
  7.4e-6 on the teammate's machine, so the redo check compares two recordings made on the
  machine that redoes.) The notes
  record what the bug was and that the first runs are void. Other arms' runs stand. A fix
  to shared code that changes another new arm's result means that arm is redone too.
- A run with a non-finite test loss in any round: reported as a failed run and not redone.
  That arm's comparisons use the remaining seeds, with the count stated in every line that
  uses it.
- The summary lists each arm's commit and every voided or failed run.

**Summary** (`runs/extra/summary.json`, copied to `docs/midway/extra_summary.json`): for
each new arm the per-seed worst-device loss and accuracy; the comparisons of §7; the canary
result per machine; both commits; the chosen `mu` and the dev-grid values; the soundness
counts of §7; the provenance of every run.

**Canary result.** For each canary run against the published run of the same arm and seed:
whether every round's per-device test loss is identical, the largest absolute difference
over all rounds and devices, and the difference in the worst-device measure.

### 6.8 Comparability guards

1. **Golden test** (`tests/test_golden.py`). A fixture recorded from the code at `8fb6017`
   (checked out in a temporary git worktree) holds, for each of the six existing arms on the
   tiny CPU model, B after every round and the logged `w`. The test requires exact equality
   on the new code. The fixture also records the torch version and platform; where those
   differ from the test machine the comparison uses an absolute tolerance of 1e-6 and the
   test output says so. The recording script is kept beside the fixture.
2. **Canary rerun**, as above.
3. **Summary checks**, as above.

Declared in advance: if a canary is not identical, the comparisons are still made against
the published 50 runs and the canary difference is reported beside them as rerun noise.

### 6.9 `scripts/plot_extra.py`

Two figures into `docs/midway/figures/`, in the style of `plot_main.py`:

- `extra_worst_loss_by_arm.png`: worst-device loss per seed for the four new arms beside the
  published B and FedAvg, mean with 95% bootstrap interval.
- `extra_device0_share.png`: device 0's mean weight (from `own_weight`) for B, FedAvg and the
  four new arms.

## 7. Reporting

Nothing is a claim. The Round 1 claim stays "not met".

- **B against each new arm** (`sb64`, `vote_referee`, `fedmgda`, `fedprox`): wins of 10 where
  B's worst-device loss is strictly lower; mean of (arm − B); 95% bootstrap interval. B's
  values are the published ones.
- **`fedprox` against `fedavg`**: the same three numbers, with `fedavg`'s published values.
- **Accuracy**: mean over devices, last 3 rounds, per new arm; gap to `fedavg` in points.
- **Per-seed table** of worst-device loss: the four new arms beside published B and `fedavg`.
- **Soundness lines**: canary result per machine; rounds with `forced` true for
  `vote_referee` (per seed and total, of 300); mean `update_norm / median_norm` for
  `fedmgda`; the `sb64` limits of §6.1.
- **Fixed wording**: the five intervals are descriptive and not corrected for multiple
  comparisons; `fedmgda` is "the simple version on trainer updates, not the oracle-gradient
  version"; `fedprox`'s `mu` was picked on dev seeds only; HO-FL and the server-held
  validation set remain not built.

## 8. Tests

Written before the code they cover.

- `tests/test_arms.py`, `vote_referee`: the two worked examples; the owner's row not counted;
  4 of 7 accepted and 3 of 6 not; an absent referee and a non-finite row do not vote; a
  harm-sentinel score votes no; none accepted gives the top-voted share with `forced` true;
  all-zero votes give even weights; weights sum to 1; the update equals `Σ w·rescaled delta`.
- `tests/test_arms.py`, `fedmgda`: two opposite deltas give 0.5/0.5 and a zero update; two
  orthogonal deltas give 0.5/0.5; a boundary case with one weight exactly 0; agreement with a
  brute-force search on random 3- and 4-proposal cases; never longer than any single delta or
  the uniform average; 1 and 3 proposals; a zero delta; repeatable.
- `tests/test_arms.py`, `fedprox`: weights and update equal `fedavg`'s exactly.
- `tests/test_propose.py`: `mu = 0` is bit-identical to a call without `mu`; `mu > 0` gives a
  shorter delta on the same batches; a very large `mu` gives a near-zero delta; the model is
  left at `B_global` with no gradients.
- `tests/test_config.py`: `mu > 0` on another arm refused; `fedprox` with `mu ≤ 0` refused;
  `config.json` omits `mu` when 0; an old config without `mu` loads.
- `tests/test_engine.py`: a 3-round tiny-model run for `vote_referee`, `fedmgda`, `fedprox`
  and for B with a small scoring batch: finite metrics, weights summing to 1 every round,
  the extra audit keys present, `recompute_w` reproducing the logged weights.
- `tests/test_golden.py`: §6.8 item 1.
- `tests/test_audit.py`: existing arms' records have exactly today's keys.
- `tests/test_extra_experiment.py`: every refusal of §6.7; skipping a complete run; the `mu`
  rule including the tie; the summary on tiny runs; the canary result; `--redo-arm` moving the
  old folders to `runs/extra_void/` and the summary accepting one commit per arm; a run with
  a non-finite loss reported as failed and left out of that arm's comparisons.
- The existing suite, including the Flower parity and robustness tests, passes unedited.

## 9. Left to the builder

Calls made in this document without asking the team leader, open to change:

- `mu` omitted from `config.json` when 0, and an absent `mu` compared as 0 (§6.4).
- Zero-length deltas in `fedmgda` (§6.3).
- The golden fixture's tolerance rule on a different torch version or platform (§6.8).
- `sb64` runs without an agreement record at score_batch 64, with the limit declared (§6.1).
- Hostname added to the per-seed hardware check (§6.7): the two laptops report the same GPU
  name and may share library versions, so the existing keys cannot tell them apart.

Free for the builder: function names inside the listed files, the fixture's file format, the
enumeration order of subsets, figure styling, console output.

## 10. Runs and GPU time

| Machine | Runs | Count | Estimate |
|---|---|---|---|
| This one (seeds 5-9) | canary B and `fedavg`, seed 5 | 2 | 0.7 h |
| This one | 4 new arms × seeds 5-9 | 20 | 6.7 h |
| **This one, total** | | **22** | **about 7.3 h** |
| Teammate's (seeds 0-4) | FedProx dev grid, seeds 200-201 | 6 | 2.4 to 3.3 h |
| Teammate's | canary B and `fedavg`, seed 0 | 2 | 0.8 to 1.1 h |
| Teammate's | 4 new arms × seeds 0-4 | 20 | 7.9 to 11.0 h |
| **Teammate's, total** | | **28** | **about 11.1 to 15.4 h** |

Estimates use 20 min per run here (main-experiment runs took 1105 to 1236 s) and 23.7 to
33 min on the teammate's machine (pilot mean to main-experiment maximum). `sb64` may be
somewhat faster and is not discounted.

**Order**

1. Code and tests on `extra-arms`; full suite green. Declaration added to
   `docs/midway/notes.md` and committed before any main-seed run.
2. `--dev-grid` on the teammate's machine (2.4 to 3.3 h). Its `runs/extra_dev/` is copied
   here and `runs/extra_dev/summary.json` committed as `docs/midway/fedprox_mu.json`. This
   commit is the run commit.
3. Both machines check out the run commit and start `--seeds` on the night of 5 Dec.
4. Copy `runs/extra/` from the teammate's machine here, run `--summarize-only`, then
   `plot_extra.py`.
