# Superquantile fallback: design

Date: 2 Dec 2026 · Team Ember Syndicate (TM-23743020186)

Builds on [the v2 design](2026-11-21-referee-devices-v2-design.md), §6 "If the gate fails".

## 1. Intent and why

The 5-seed pilot failed its gate. Referee mixing had a lower worst-device test loss than
uniform mixing on 0 of 5 seeds and than the trainers-only program on 2 of 5; the rule needed
4 of 5 against both.

| Seed | Referee | Uniform | Trainers-only |
|---|---|---|---|
| 100 | 0.790 | 0.510 | 0.490 |
| 101 | 0.585 | 0.526 | 0.526 |
| 102 | 0.472 | 0.437 | 0.476 |
| 103 | 0.479 | 0.400 | 0.797 |
| 104 | 1.117 | 0.501 | 0.551 |

Frozen config of that run: 4 trainers + 4 inference-only, 30 rounds, lr 1e-4, score_batch 256,
4-bit referees, commit `620cac5` (on the teammate's machine, not yet on GitHub).

Why it lost, from the audit logs of the 5-node dev runs (seed 200): the referee applied no
update in about three quarters of the rounds. In every stalled round the worst-off device was
hurt by every proposal, at every step size (tested at full, half and quarter size on branch
`step-ladder`). The referee refused correctly, but a model that stops moving loses to one
that keeps averaging.

The abstract and the v2 design declared the response in advance: switch to superquantile
aggregation over the trainers' updates, keep the referees for scoring and the audit log, drop
the weak-device proposal (v2 §5.2), and report the 9-of-10 claim as not met.

## 2. Goals, non-goals, anti-goals

**Goals**

1. A fallback mixing rule that applies an update every round and still favours the worst-off.
2. Choose between two candidate rules on the dev seeds, by a rule written down here before
   any run.
3. Keep every device scoring every proposal, so the audit log still shows who each update
   helped.

**Non-goals**

- The 10-seed main experiment, baselines and plots (the Phase 2 plan).
- Weak devices producing proposals (v2 §5.2, dropped by the failed gate).
- Support for the step ladder in the new arms.

**Anti-goals**

- Rerunning or retuning anything on pilot seeds 100-104.
- Choosing the candidate, or any setting, after looking at main seeds 0-9.
- Inventing a new pass/fail claim for the fallback after seeing its numbers.

## 3. Constraints

- `lam = 1`, `tail_frac = 0.25` and `se_cut = 1` stay as the abstract fixed them.
- Dev seeds 200-201 only, through a script that refuses other seeds.
- Same data, model and run settings as the pilot's frozen config.
- Finals are 15-18 Dec; the main experiment must still fit after this.

## 4. Approaches considered

| Option | What it is | Trade-off |
|---|---|---|
| **A. Textbook superquantile** | Weight trainers by their own loss (as in Δ-FL, Pillutla et al., code at `krishnap25/simplicial-fl`), blended with an even share | Matches the abstract's description of superquantile. Weak devices have no vote; it sees only trainers' losses |
| **B. Superquantile over all eight devices** | The existing referee program with the weights forced to sum to 1, so the least harmful mix for the worst-off quarter is always applied | Weak devices keep their vote and the stall is gone. Untested; judges may question the name |
| C. FedFV or q-FedAvg | A released fairness rule | Not what was declared; no better fit for weak devices. Possible baseline rows |
| D. Forward-only training on weak devices | Fix the root cause | Largest build; dropped by our own gate rule |

**Chosen by the team (2 Dec): build A and B, and let a bake-off on the dev seeds decide.**
The logs cannot say which is better; only a run can.

A web search on 2 Dec found one relevant warning: "When More Parameters Hurt" (arXiv
2605.08992) reports that for LoRA under label skew, reweighting the aggregation alone may not
protect the worst client. Either candidate may therefore still lose to uniform.

## 5. The design

Both candidates are new arms next to `fedavg`, `uniform`, `referee` and
`referee_trainers_only`. Propose, rescale to the median norm, Score and Audit are unchanged.
Only the weights differ. The `referee` arms stay as they are, so the pilot can be replayed.

### 5.1 Arm `superquantile` (candidate A)

- Each trainer that proposed is ranked by its own current loss: the monitor loss it already
  reports each round (its fixed validation batch, at the current global B). Absolute loss, not
  loss above the start.
- Tail weights: the worst `tail_frac` of the proposers, by equal mass, with the boundary
  trainer taken fractionally (the Δ-FL rule). With 4 proposers and 0.25 that is the single
  worst trainer.
- Final weights: `(tail + lam * even) / (1 + lam)`. With 4 proposers: 0.625 for the worst,
  0.125 for each other. The weights always sum to 1.
- A proposer with no finite loss this round gets only its even share. If no proposer has a
  finite loss, the round uses even weights and the audit note says so.

### 5.2 Arm `superquantile_referee` (candidate B)

- The same linear program as `referee` (all present devices' scores, one-standard-error cut,
  absent-row fill rule), with one change: `sum(w) = 1` instead of `sum(w) <= 1`.
- If the program cannot be solved (no referee present, solver failure), the round uses even
  weights and the audit note says so.

### 5.3 Audit and replay

- The audit record keeps its shape: `w`, shares, the full score table, leave-one-out for B.
- `recompute_w` replays both new arms from a record.
- `no_update` is expected to be false in every round of both arms; a test checks it.

### 5.4 Bake-off (rule fixed here, before any run)

- Script `scripts/bakeoff.py`: seeds 200 and 201; arms `superquantile`,
  `superquantile_referee`, `uniform`; 8 nodes (4 + 4), 30 rounds, lr 1e-4, score_batch 256,
  4-bit referees. Six runs; finished runs are skipped on restart.
- Measure: the pilot's, worst-device test loss over all 8 devices, mean of the last 3 rounds.
- **Selection rule:** B is chosen only if it is strictly lower than A on both seeds. In every
  other case A is chosen, because A is the declared method.
- The chosen arm is the fallback for the main experiment. The other is reported as a
  comparison row. Uniform is printed for context and does not affect the choice.
- If the chosen arm is worse than uniform on both dev seeds, it still goes forward as
  declared; the script prints a warning and the team is told before main seeds are spent.
- The script writes the table and the choice to `runs/bakeoff/summary.json`; the result is
  copied to `docs/midway/notes.md`.

## 6. Calls made in this design (check these)

1. A blends the tail with an even share using the abstract's `lam = 1`, instead of the pure
   Δ-FL cut that would drop three of four trainers each round.
2. A ranks by absolute loss, as the abstract's table describes superquantile.
3. B is one constraint away from the failed referee program, on purpose: it isolates the
   stall as the cause.
4. Both arms fall back to even weights, never to "no update".
5. A wins ties and split results.
6. Bake-off settings copy the pilot's frozen config, including score_batch 256.
7. Work happens on branch `superquantile-fallback`. The teammate first pushes the pilot
   result (freeze commit, agreement record, `pilot_summary.json`) to `main`.

## 7. Left to the builder

- Function and parameter names, where the tail-weight helper lives.
- Whether the Flower app runs the new arms or refuses them clearly; either is acceptable for
  the bake-off, which uses the in-process engine.
- Test cases beyond: weights sum to 1; hand-made tables with known answers for A and B; A
  with missing losses; B equals `referee` when the referee's weights already sum to 1; replay.
