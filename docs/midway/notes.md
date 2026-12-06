# Midway notes

## mv5: first real 5-node run (Task 7 Step 5)

- Command: `python scripts/run.py --name mv5 --seed 200 --arm referee`
- Hardware: RTX 4060 Laptop 8 GB, driver 595.99. Wall time 757 s (setup 51 s), 30 rounds.
- Config: defaults (lr 5e-4, rounds 30, score_batch 64, 4-bit referees, 2 trainers + 3 infer-only).
- Round 0 -> 1: mean test accuracy 0.57 -> 0.87 (per device 0.86 / 0.83 / 0.84 / 0.91 / 0.91).
- After round 1 the referee applied an update only once more (round 16, w=[1,0]):
  **28 of 30 rounds were no-update**. Final per-device accuracy 0.86 / 0.83 / 0.83 / 0.84 / 0.95.
  Round 16 traded device 3 (0.91 -> 0.84) for device 4 (0.91 -> 0.95).
- Why it stalls: every round, each proposal hurts some device on the scoring batch.
  Trainer 1's proposal costs devices 0, 2 and 4 between 1 and 3.8 nats (non-IID overshoot),
  and trainer 0's gains are small and within about 1 se. The worst-off objective then
  picks w=0.
- Plots: `runs/mv5/curves.png`.

## mv5_lr1e-4: lower learning rate (dev seed 200)

- Command: `python scripts/run.py --name mv5_lr1e-4 --seed 200 --arm referee --lr 1e-4`; wall 754 s.
- Updates applied in 7 of 30 rounds (rounds 1-4, 9 with w=0.55, 10, 17), against 2 for mv5.
  Trainer 1's proposal was never accepted in either run (w[1] = 0 every round).
- Accuracy climbs gradually instead of in one jump: mean 0.565 -> 0.78 (r1) -> 0.86 (r5) -> 0.880 (r10-15),
  worst device 0.843 at r10-15 (mv5: mean 0.872, worst 0.835).
- Round 17 update lowered the worst device on test (device 1: 0.843 -> 0.812), so the final
  worst device (0.812) is below mv5's (0.834). The scoring batch did not predict that.
- Still stalls after round 10. One seed, no noise floor yet: differences of about 0.01 are not
  conclusive.
- Plots: `runs/mv5_lr1e-4/curves.png`.

## mv5_lr1e-4_sb128: lower lr and scoring batch 128 (dev seed 200)

- Command: `python scripts/run.py --name mv5_lr1e-4_sb128 --seed 200 --arm referee --lr 1e-4 --score-batch 128`.
- Stopped by hand after round 29 of 30 (GPU needed elsewhere), so no `run_summary.json` or curves.
- Updates applied in 7 of 29 rounds (1-5, 7, 18). Trainer 1's proposal was again never accepted.
- At round 29: mean test accuracy 0.883, worst device 0.849. Best of the three dev runs on both
  (mv5: 0.863 / 0.834, mv5_lr1e-4: 0.878 / 0.812), but one seed only.
- The no-update share is still about 0.76, far above the stall rule's 0.30, so the stall check
  is expected to push score_batch to 256.

## Decision: lr 1e-4

- `RunConfig.lr` and `[tool.flwr.app.config] lr` set to 1e-4 (was 5e-4). Full test suite passes.
- score_batch stays 64 in the code until the agreement check and stall check settle it
  (see `docs/midway/PILOT_RUNBOOK.md`).

## Pilot result: GATE FAIL (run by the teammate, recorded 2 Dec)

- Source: `docs/midway/pilot_summary.json`, the `runs/pilot/summary.json` written by
  `scripts/pilot.py` on the teammate's machine (host NIRMAL, RTX 4060 Laptop GPU) and sent to
  the team leader directly.
- Frozen config: 4 trainers + 4 inference-only, 30 rounds, lr 1e-4, score_batch 256, 4-bit
  referees. Freeze commit `620cac5`; working tree clean for all 15 runs.
- The 15 run folders (config, data fingerprints, per-round metrics, full audit log, provenance)
  are in `docs/midway/pilot_runs/`, copied from the teammate's `runs/pilot/`. Recomputing the
  worst-device loss from each `metrics.jsonl` reproduces every number in the summary.
- **Still not in this repository:** the freeze commit `620cac5` and the agreement-check record
  (`agreement_sb*.json`) exist only on that machine.
- Rounds with no update, of 30: referee 28, 23, 25, 22, 26 (seeds 100-104); trainers-only 24,
  20, 24, 27, 25; uniform 0 on every seed.
- Wall time per 8-node run: 20.9 to 27.9 min, mean 23.7; 5.9 h for the 15 runs.
- Worst-device test loss, mean of the last 3 rounds (lower is better):

| Seed | Referee | Uniform | Trainers-only |
|---|---|---|---|
| 100 | 0.790 | 0.510 | 0.490 |
| 101 | 0.585 | 0.526 | 0.526 |
| 102 | 0.472 | 0.437 | 0.476 |
| 103 | 0.479 | 0.400 | 0.797 |
| 104 | 1.117 | 0.501 | 0.551 |

- Wins against uniform: 0 of 5. Wins against trainers-only: 2 of 5. The rule needed 4 of 5
  against both, so the gate fails and the pre-declared switch to superquantile aggregation
  applies. See `docs/superpowers/specs/2026-12-02-superquantile-fallback-design.md`.
- Pilot seeds 100-104 are used up; they are not rerun with other settings.

## Bake-off: superquantile fallback (dev seeds 200-201, run 2 Dec)

- Command (branch `superquantile-fallback`, code at `c5477e2`):
  `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/bakeoff.py 2>&1 | tee -a runs/bakeoff.log`
- Settings, as in the pilot: 4 trainers + 4 inference-only, 30 rounds, lr 1e-4,
  score_batch 256, 4-bit referees, lam 1, tail_frac 0.25, se_cut 1.
- Machine: RTX 4060 laptop GPU (8 GB). The run was stopped once during
  `superquantile_referee_s200` (round 4) and restarted with the same command; that run was
  redone from round 0 and the finished `superquantile_s200` was skipped.
- Worst-device test loss over all 8 devices, mean of the last 3 rounds (lower is better):

| Seed | A: superquantile | B: superquantile_referee | Uniform |
|---|---|---|---|
| 200 | 0.759 | 0.444 | 0.505 |
| 201 | 0.464 | 0.354 | 0.635 |

- `B lower than A on 2 of 2 seeds` -> **chosen: `superquantile_referee`** (rule fixed in the
  design before any run). A is reported as a comparison row.
- The warning "the chosen arm is worse than uniform on both seeds" was **not** printed: B is
  lower than uniform on both dev seeds.
- Soundness: in all four superquantile runs every round has `no_update` false and weights
  summing to 1 (30 of 30 rounds each). The stall is gone.
- Wall time per run: 1145 to 1221 s (19.1 to 20.4 min); `superquantile_s200` took 1170 s.
- Summary: `docs/midway/bakeoff_summary.json` (copy of `runs/bakeoff/summary.json`).
- Dev-seed results only; nothing here was run on pilot seeds 100-104 or main seeds 0-9.

## Main experiment: declared before any run (2 Dec)

Written and committed before any main seed (0-9) is run. Nothing here changes after a result
is seen.

- Script: `scripts/main_experiment.py`. Seeds 0-9, all five arms of a seed on one machine.
- Arms: `superquantile_referee` (B, the fallback chosen by the bake-off), `uniform`,
  `fedavg`, `referee_trainers_only`, `superquantile` (A, comparison row).
- Settings, as in the pilot and the bake-off: 4 trainers + 4 inference-only, 30 rounds,
  lr 1e-4, score_batch 256, 4-bit referees, lam 1, tail_frac 0.25, se_cut 1. They are set
  explicitly in the script (the repository's `RunConfig` default `score_batch` is 64).
- Measure: worst-device test loss over all 8 devices, mean of the last 3 rounds. Paired by
  seed; B wins a seed against an arm when its value is strictly lower.
- Reported for B against each other arm: wins out of 10, mean reduction with a 95% bootstrap
  interval. Accuracy: mean over devices of test accuracy, mean of the last 3 rounds; B's gap
  to `fedavg` in percentage points.
- Claim: the Round 1 claim (lower worst-device loss in at least 9 of 10 paired seeds) is
  reported as not met, as declared when the pilot gate failed. No new pass/fail claim is
  made for the fallback; the numbers above are reported as they come out.
- Soundness: every run records its git commit, GPU and library versions. The summary refuses
  runs from different commits, from a dirty tree, or with the arms of one seed on different
  data or hardware.
- Not in this experiment: the zeroth-order baseline, FedProx-LoRA, FedMGDA+, the dropout sweep
  and the ablations (not built yet).

## Main experiment result (seeds 0-9, finished 3 Dec)

- Commit `8fb6017` on both machines; clean tree for all 50 runs. Seeds 0-4 on the teammate's
  machine (RTX 4060 laptop, WSL), seeds 5-9 on this one (RTX 4060 laptop). Run times
  1105-2003 s each (seeds 5-9 here: 1105-1236 s; seeds 0-4 on the teammate's machine: up to
  2003 s); each half took about 8-9 h, run in parallel overnight.
- Command for the summary: `python scripts/main_experiment.py --summarize-only` (output in
  `docs/midway/main_summary.json`). The script accepted every run (same commit, same data
  within each seed, same hardware within each seed).
- Worst-device test loss over all 8 devices, mean of the last 3 rounds (lower is better):

| Seed | B: superquantile_referee | Uniform | FedAvg | Trainers-only | A: superquantile |
|---|---|---|---|---|---|
| 0 | 0.513 | 0.449 | 0.488 | 0.485 | 0.460 |
| 1 | 0.398 | 0.487 | 0.393 | 0.642 | 0.548 |
| 2 | 0.394 | 0.413 | 0.352 | 0.424 | 0.440 |
| 3 | 0.469 | 0.466 | 0.482 | 0.420 | 0.461 |
| 4 | 0.437 | 0.716 | 0.469 | 0.521 | 0.851 |
| 5 | 0.573 | 0.488 | 0.425 | 0.478 | 0.412 |
| 6 | 0.481 | 0.456 | 0.503 | 0.445 | 0.613 |
| 7 | 0.569 | 0.466 | 0.449 | 0.574 | 0.685 |
| 8 | 0.433 | 0.708 | 0.411 | 0.739 | 0.629 |
| 9 | 0.373 | 0.530 | 0.378 | 0.500 | 0.428 |
| Mean | 0.464 | 0.518 | 0.435 | 0.523 | 0.553 |

- B against each arm (wins of 10; mean reduction, 95% bootstrap interval):
  - uniform: 5 of 10; +0.054 (-0.025 to +0.140)
  - fedavg: 4 of 10; -0.029 (-0.067 to +0.003)
  - trainers-only: 6 of 10; +0.059 (-0.014 to +0.141)
  - superquantile (A): 7 of 10; +0.089 (+0.000 to +0.183)
- Accuracy (mean over devices, last 3 rounds): B 89.23%, uniform 88.64%, fedavg 89.58%,
  trainers-only 86.38%, A 87.90%. B minus fedavg: -0.36 points (within 1 point).
- Claim: the Round 1 claim (at least 9 of 10 paired wins) is not met, as declared.
- Soundness: in all 20 superquantile runs every round applied an update with weights
  summing to 1 (no stall).

### Figures (`python scripts/plot_main.py`, in `docs/midway/figures/`)

- `worst_loss_by_arm.png`: worst-device loss per seed and arm, mean with 95% bootstrap interval.
- `paired_vs_B.png`: each arm minus B, paired by seed; above zero means B was lower.
- `worst_loss_curve.png`: worst-device loss per round, mean over the 10 seeds.
- `proposer_share_B.png`: B's mean weight on each trainer's proposal, all rounds and seeds:
  device 0 (60% of the data) 0.82, devices 1-3 0.03, 0.04, 0.10. Per seed, device 0's share
  under B is 0.97, 0.97, 1.00, 0.83, 0.99, 0.62, 0.97, 0.76, 0.26, 0.87 (seeds 0-9). For
  comparison, FedAvg (weights by example count) gives device 0 0.795 on average and uniform
  gives 0.25. So B leaves the data-rich device about as dominant as FedAvg does; it does not
  reduce its weight. The finals-checklist slide "the 60%-data node does not dominate" is not
  supported by these runs; report it as a limit.

## Extra arms: declared before any run (3 Dec)

Written and committed before any main seed (0-9) is run with the new arms. Nothing here
changes after a result is seen. Design:
`docs/superpowers/specs/2026-12-03-extra-arms-design.md`.

- Script: `scripts/extra_experiment.py`. Seeds 0-9; seeds 0-4 on the teammate's machine and
  5-9 on this one, as in the main experiment. All new runs on one commit.
- New arms, 10 runs each, with the main experiment's settings (4 trainers + 4
  inference-only, 30 rounds, lr 1e-4, score_batch 256, 4-bit referees, lam 1, tail_frac 0.25,
  se_cut 1) unless stated:
  - `sb64`: B (`superquantile_referee`) with score_batch 64. The monitor batch is then also
    64, and training batches differ from B's run of the same seed; the data split, model
    initialisation and test sets are the same per seed. The agreement check between 4-bit
    and full-precision scores was run at score_batch 128, not at 64, so this result includes
    any extra disagreement of 4-bit scores at the smaller batch.
  - `vote_referee`: each referee votes yes on a proposal when gain - se_cut * se > 0. The
    proposal's owner does not vote. A proposal is accepted with strictly more than half of
    the votes cast. Equal weights over accepted proposals, on median-rescaled updates. If
    none is accepted, the proposals with the most yes votes share the weight (a full step,
    as B always takes).
  - `fedmgda`: the minimum-norm convex combination of the four trainers' median-rescaled
    updates, solved exactly, applied without rescaling (server step size 1, not tuned). This
    is the simple version on trainer updates, not the "FedMGDA+ (oracle gradients)" baseline
    named in Round 1: the inference-only devices' objectives do not enter the weights.
  - `fedprox`: FedAvg with the term (mu/2) * ||B - B_global||^2 in local training.
- FedProx's mu: tried at 0.01, 0.1 and 1.0 on dev seeds 200 and 201 only. The value with the
  lowest worst-device test loss (mean of the last 3 rounds) averaged over the two dev seeds
  is used; a tie goes to the smaller value. It is recorded in `docs/midway/fedprox_mu.json`
  before any main-seed run and used whatever it looks like against `fedavg`. (0.001 was
  dropped from the grid after a check on dev seed 200 showed it changes the local update by
  under 0.5%.)
- Measure, as before: worst-device test loss over all 8 devices, mean of the last 3 rounds;
  paired by seed; a win is strictly lower.
- Reported: B against each new arm (wins of 10, mean difference, 95% bootstrap interval),
  with B's published values from commit `8fb6017`; `fedprox` against `fedavg` in the same
  form; each new arm's accuracy and its gap to `fedavg` in points; the number of
  `vote_referee` rounds where nothing was accepted; `fedmgda`'s update length relative to
  the median proposal.
- Comparing with the 50 published runs: B and `fedavg` are not rerun on all seeds. Instead
  (1) a test checks that the six existing arms give exactly the same result on the new code
  as at `8fb6017` on a small CPU model; (2) B and `fedavg` are rerun for one seed on each
  machine (seed 0 there, seed 5 here) and the difference from the published runs is
  reported; (3) the summary refuses new runs from more than one commit or a dirty tree, and
  any seed whose new runs differ from its published runs in data, machine, GPU or library
  versions. If a rerun is not identical, the comparisons are still made against the
  published runs and the difference is reported as rerun noise.
- If something goes wrong after main-seed results exist: an interrupted run is restarted on
  the same commit. If a bug is found in a new arm after any of its main-seed runs finished,
  it is fixed and all 10 runs of that arm (only) are redone at the new commit; the first
  runs are kept, marked void, and the bug is recorded here. A run with a non-finite test
  loss is reported as failed and not redone; that arm's comparisons use the remaining
  seeds, with the count stated.
- Claim: none. The Round 1 claim stays "not met". The intervals are descriptive and not
  corrected for multiple comparisons.
- Still not built: the zeroth-order baseline (HO-FL), the server-held validation set, the
  dropout sweep, FedMGDA+ with oracle gradients.
- Amended 4 Dec, after seeds 0-4 finished on the teammate's machine and before any extra-arm
  result was summarised or compared: this machine was not available, so seeds 5-9 also run
  on the teammate's machine (NIRMAL, RTX 4060 Laptop, same library versions). For seeds 5-9
  only, the new runs' hostname may differ from their published runs'; the GPU model and
  library versions must still match, and the summary lists these seeds. The seed-5 canary
  therefore measures the rerun noise across the two laptops, and is reported beside the
  results. The change needed one code commit after the run commit (`scripts/extra_experiment.py`
  only); an arm's runs may span the run commit and that commit because `referee/` is
  identical at both, which the summary checks (git tree hash). No setting, arm or comparison
  changed.

### Extra arms: how to run

1. Teammate's machine, on `extra-arms`: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/extra_experiment.py --dev-grid 2>&1 | tee -a runs/extra_dev.log` (6 runs, about 2.4-3.3 h). Send `runs/extra_dev/` and the log to this machine.
2. This machine: copy the teammate's `runs/extra_dev/` to `runs/extra_dev/`, then `cp runs/extra_dev/summary.json docs/midway/fedprox_mu.json`, commit it, push. This commit is the run commit.
3. Teammate's machine, on the run commit: `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/extra_experiment.py --seeds 0,1,2,3,4 2>&1 | tee -a runs/extra_s0-4.log`
4. Teammate's machine (amended 4 Dec), on the commit that allows it: copy this machine's `runs/main/<arm>_s<seed>/` for seeds 5-9 (25 folders) into its `runs/main/`, then `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/extra_experiment.py --seeds 5,6,7,8,9 2>&1 | tee -a runs/extra_s5-9.log`
5. Copy the teammate's `runs/extra/` here (and their `runs/extra_void/`, if a redo moved any runs there), then `--summarize-only`, `cp runs/extra/summary.json docs/midway/extra_summary.json`, `python scripts/plot_extra.py`.
6. A bug in one arm after its runs finished: fix, commit, then `--redo-arm <label> --seeds ...` on each machine.

## Extra arms result (seeds 0-9, finished 5 Dec)

- All 50 runs on the teammate's machine (NIRMAL, RTX 4060 laptop, WSL): the dev grid at
  `6639558`, seeds 0-4 at the run commit `60abd9f`, seeds 5-9 at `7a67f89` (the 4 Dec
  amendment; `referee/` identical to `60abd9f`). Clean tree for every run. Run times 762-1835 s;
  seeds 0-4 took 7.6 h, seeds 5-9 7.8 h.
- FedProx `mu` from the dev grid (seeds 200-201, mean worst-device loss): 0.01 → 0.4488,
  0.1 → 0.4535, 1.0 → 0.4498. Chosen: 0.01 (`docs/midway/fedprox_mu.json`).
- Command for the summary: `python scripts/extra_experiment.py --summarize-only` (output in
  `docs/midway/extra_summary.json`), run on both machines with identical output. It accepted
  every run (published runs at `8fb6017`; each arm's commits with identical `referee/`; data,
  GPU and library versions as the published B run of each seed; hostname differs for seeds
  5-9 only, as amended). No failed or voided runs.
- Worst-device test loss over all 8 devices, mean of the last 3 rounds (lower is better).
  B and FedAvg are the published values:

| Seed | B: superquantile_referee | FedAvg | sb64 | Vote referee | FedMGDA | FedProx |
|---|---|---|---|---|---|---|
| 0 | 0.513 | 0.488 | 0.506 | 0.543 | 0.547 | 0.487 |
| 1 | 0.398 | 0.393 | 0.416 | 0.407 | 0.498 | 0.398 |
| 2 | 0.394 | 0.352 | 0.347 | 0.389 | 0.443 | 0.354 |
| 3 | 0.469 | 0.482 | 0.438 | 0.500 | 0.438 | 0.478 |
| 4 | 0.437 | 0.469 | 0.439 | 0.570 | 0.615 | 0.475 |
| 5 | 0.573 | 0.425 | 0.461 | 0.529 | 0.541 | 0.429 |
| 6 | 0.481 | 0.503 | 0.383 | 0.442 | 0.459 | 0.499 |
| 7 | 0.569 | 0.449 | 0.513 | 0.580 | 0.483 | 0.469 |
| 8 | 0.433 | 0.411 | 0.745 | 0.700 | 0.719 | 0.419 |
| 9 | 0.373 | 0.378 | 0.405 | 0.435 | 0.524 | 0.378 |
| Mean | 0.464 | 0.435 | 0.465 | 0.509 | 0.527 | 0.439 |

- B against each new arm (B lower on how many of 10; mean of arm minus B, 95% bootstrap
  interval):
  - sb64: 4 of 10; +0.001 (-0.056 to +0.080)
  - vote_referee: 7 of 10; +0.045 (-0.002 to +0.105)
  - fedmgda: 6 of 10; +0.063 (-0.002 to +0.132)
  - fedprox: 4 of 10; -0.025 (-0.062 to +0.004)
- FedProx against FedAvg: FedProx lower on 4 of 10; mean of FedProx minus FedAvg +0.004
  (-0.000 to +0.008). With `mu` 0.01 FedProx behaves almost exactly like FedAvg.
- Accuracy (mean over devices, last 3 rounds): sb64 89.31%, vote_referee 88.91%, fedmgda
  88.48%, fedprox 89.54% (FedAvg 89.58%). Gap to FedAvg: -0.27, -0.68, -1.10, -0.04 points.
- Claim: none. The Round 1 claim stays "not met". The five intervals are descriptive and not
  corrected for multiple comparisons.
- Soundness:
  - Canary (published run rerun on the new code): seed 0, B and FedAvg, both identical in
    every round and device. Seed 5, rerun on the teammate's laptop against this laptop's
    published run: FedAvg identical; B not identical, largest per-device difference 0.044,
    worst-device measure 0.028 lower on the rerun. So rerunning B on the other laptop moves
    its worst-device loss by about as much as the fedprox-B difference. The comparisons
    above use the published B for every seed, as declared; for seeds 5-9 they mix the two
    laptops, and this is their rerun noise. FedAvg's weights do not depend on the scores;
    B's do.
  - vote_referee: no proposal had a majority in 173 of 300 rounds (per seed 19, 18, 17, 16,
    16, 17, 18, 17, 19, 16), so most of its steps were the forced top-voted step.
  - fedmgda: update length 0.48 of the median proposal's on average (all 300 rounds).
- Limits, as declared: `fedmgda` is "the simple version on trainer updates, not the
  oracle-gradient version"; `fedprox`'s `mu` was picked on dev seeds only; `sb64` also uses a
  monitor batch of 64, its training batches differ from B's run of the same seed, and there
  is no 4-bit agreement record at score_batch 64. HO-FL and the server-held validation set
  remain not built.

### Figures (`python scripts/plot_extra.py`, in `docs/midway/figures/`)

- `extra_worst_loss_by_arm.png`: worst-device loss per seed for B, FedAvg and the four new
  arms, mean with 95% bootstrap interval. Seed 8 is the outlier for sb64 (0.745),
  vote_referee (0.700) and fedmgda (0.719); B's seed 8 is 0.433.
- `extra_device0_share.png`: mean weight on device 0's proposal (60% of the data), all
  rounds and seeds: B 0.82, FedAvg 0.80, sb64 0.83, vote_referee 0.79, fedprox 0.80,
  fedmgda 0.17. FedMGDA is the only arm that does not let the data-rich device dominate; it
  is also the arm with the highest worst-device loss.
