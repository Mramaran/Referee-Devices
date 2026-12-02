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
