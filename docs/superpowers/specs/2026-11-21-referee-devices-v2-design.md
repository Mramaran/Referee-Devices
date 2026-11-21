# Referee Devices v2: design

Date: 21 Nov 2026 · Team Ember Syndicate (TM-23743020186) · Perceptron Hackathon, Theme 1 Problem 1

Companion files: [HACKATHON_INFO.md](../../../HACKATHON_INFO.md) (rules, dates, rubric) and the Round 1 abstract [Perceptron2026_TM-23743020186.pdf](../../../Perceptron2026_TM-23743020186.pdf). The abstract's four-step round (Propose, Score, Mix, Audit) is the baseline this document builds on; it is not repeated in full here.

## 1. Intent and why

We were shortlisted at rank 5 in our theme (4.8/5) on the plan alone. The finals (15–18 Dec 2026) re-score about 30 finalists across all themes on a working build, and only the top 3 overall win. No code exists yet.

Before building, we close the holes in the idea that a joint panel of Optiver judges and IIT Bombay professors would find. The Midway Check (1 Dec) flags teams that pivot away from their abstract, so every change here strengthens Referee Devices and none replaces it.

## 2. Goals, non-goals, anti-goals

**Goals**

1. Answer all three bullets of the problem statement with a measured result each: weak devices meaningfully contribute, training is stable under dropout, a data-rich device does not dominate.
2. Keep the committed Round 1 claim intact and testable (worst-device loss lower in ≥ 9 of 10 paired seeds against uniform mixing, the no-inference-only-rows program and the zeroth-order baseline, with mean accuracy within 1 point of FedAvg-LoRA).
3. Turn the abstract's stated limit ("inference-only devices vote but cannot add directions") into a result, through the weak-device proposal in §5.
4. Have an answer, backed by a number, to each predictable judge question in §5.1.

**Non-goals**

- Secure aggregation or formal privacy guarantees.
- Models larger than OPT-125M, or more than 8 nodes.
- A defence that makes the method safe against colluding or strategic referees.

**Anti-goals** (failure even if it works)

- Anything that reads as a pivot at the Midway Check.
- A live demo that depends on venue Wi-Fi or a single fragile device with no recorded fallback.
- Headline numbers from fewer seeds than promised, or from seeds chosen after seeing results.
- The new piece (§5.2) delaying the committed scope.

## 3. Constraints

- Three people; free Colab and Kaggle GPUs plus one personal GPU; target under 1 hour of T4 per run.
- Stack fixed by the abstract: OPT-125M, Hugging Face PEFT LoRA with A frozen (FFA-LoRA), Flower custom strategy, AG News with a Dirichlet label split, one capable node holding 60%.
- Midway report is one page, submitted once, by the team leader only.
- 24 days from today to the finals.

## 4. Approaches considered

| Option | What it is | Trade-off |
|---|---|---|
| A. Harden | Same four steps; add missing baselines, a cost table, a lying-referee test, harder data, one real device | Lowest risk, consistent with the abstract, adds no new idea |
| **B. Harden + weak devices propose (chosen)** | A, plus inference-only devices jointly produce one extra proposal with forward passes only | Answers challenge bullet 1 literally; about a week more work; the weak proposal may earn little weight |
| C. Reframe | New framing such as an auction or market mechanism | Reads as a pivot; discards what was shortlisted |

The team chose **B**. Claude's recommendation, accepted with that choice: A is the committed scope, and the weak-device proposal is built only after the 5-seed pilot passes, and presented as a stretch goal.

## 5. The design

### 5.1 Committed scope (option A)

The round stays Propose → Score → Mix → Audit as in the abstract. Changes and additions:

**Novelty defence.** The closest prior art is loss-based fair reweighting: AAggFF (ICML 2024, code released) and FedFV. Both reweight *clients* using each client's own loss, and every client trains. Ours scores each *proposal* separately on every device, and scorers never train. Add both as rows in the comparison table, and run AAggFF as a baseline over the trainers' updates.

**Cost.** Report, per device per round: bytes down, bytes up, forward passes, backward passes, wall time, peak memory. The table sits next to FedAvg-LoRA's. Referees download K adapters per round, so downlink is about K times FedAvg's; the table states this directly and gives the absolute size (B-only adapters are small). An ablation has each referee score only s of the proposals per round; a proposal a referee did not score is filled with the worst score any other device gave it, which is the same rule the abstract already uses for absent referees.

**Lying referee.** One stress test: 1 of 8 referees reports sign-flipped gains. Report slowdown and worst-device loss against the honest run. The argument to make is that a liar can only block or slow updates, because every applied update is a non-negative mix of norm-bounded trainer proposals. An optional variant clips each proposal's reported gains to the 10th–90th percentile across referees; report what that costs a genuinely unusual honest device. The stated limit stays honest: noisy referees handled, a single liar measured, collusion out of scope.

**Harder evidence.** AG News with the Dirichlet split remains the primary, committed benchmark. Two additions:
- A *hard split* of AG News where one class is held about 90% by inference-only devices and by the smallest trainer. This is where worst-device gaps should be visible.
- A second dataset, 20 Newsgroups, as a stretch run with the same protocol.

**Mixing step is not trivial.** The 5-node minimum demo keeps the abstract's 2 trainers + 3 inference-only. The 8-node run (4 + 4) is the one shown for the mixing weights and the proposer-share plot.

**Prediction check.** The audit log's predicted-against-realised gain becomes a plot. As an ablation, a verify step: devices score the chosen mix with one more forward pass, and the server halves the step if the realised worst-quarter shortfall got worse.

**Real device.** One CPU-only machine (a laptop with no GPU in use, or a Raspberry Pi if available) joins the live demo as a referee over Flower's network transport, doing forward passes only, with its memory and time per round shown. The simulated referees use 4-bit as promised. A recorded run is the fallback.

### 5.1a Kept from the abstract, and seed counts

Nothing the abstract promised is dropped. Still in scope: FedProx-LoRA, FedMGDA+ with oracle gradients, the Zeno-style and BaFFLe-style ablations, the smaller scoring batch, the leave-one-referee-out log, and the composability run (referee mixing over the zeroth-order baseline's updates, with SVD truncation).

| Tier | Arms | Seeds |
|---|---|---|
| Headline | Referee mixing, uniform mixing, no-inference-only-rows program, zeroth-order baseline, FedAvg-LoRA, FedProx-LoRA, FedMGDA+ | 10 paired |
| Supporting | AAggFF, all ablations, dropout sweep, hard split, lying referee, composability, §5.2 | 5 paired (the first five of the ten) |

Run length is set so that a single run fits well under the 1-hour budget; if total GPU hours still do not fit, shorten rounds for every arm equally before reducing headline seeds.

### 5.1b Measurement practice borrowed from kimi-k3-in-c

Source: the open-source engine [kimi-k3-in-c](https://github.com/FareedKhan-dev/kimi-k3-in-c) (Apache-2.0) and a write-up of its numbers. It runs a very large model for inference by streaming weights from disk. We take none of its code or its method; we take three ways it proves its claims. All three are evidence for what the abstract already promises, so none is a change of plan. In priority order:

**1. Weak referees must give the same verdict (do this before the pilot).** The engine checks its output is byte-identical at every memory budget. Ours cannot be identical, because a 4-bit or CPU referee rounds differently from a full-precision one. So measure it: on the same proposals and the same validation batch, compare the gains reported by a full-precision referee, a 4-bit referee and the CPU referee. Report the rank agreement between them and the size of the disagreement against the size of the gains and their standard errors. If the disagreement is as large as the gains, the scoring step is not trustworthy as designed; raise the scoring batch or drop 4-bit to 8-bit, and say so. This takes an hour or two and guards the assumption everything else rests on.

**2. Enforce "too weak to train" with a hard memory cap (for the demo).** The engine measured its memory ladder under an operating-system cap with swap off, so an over-budget run dies instead of slowing down: `systemd-run --scope --user -q -p MemoryMax=<cap> -p MemorySwapMax=0 <command>`. Do the same for the real referee: under one cap, the training command is killed and the scoring command completes. Report peak memory from the process itself after the run (the engine's rule: quote the measured peak, not the planned figure).
- Choose the cap by measuring both peaks first, with the same batch size and sequence length the trainers actually use. Do not inflate the training configuration to widen the gap.
- OPT-125M is small, so the gap between scoring and training may be modest. Published measurements say training memory is dominated by stored activations, which LoRA does not remove, so a gap is expected, but its size is unknown until measured. If it is under about 30%, show the two peaks as a table and skip the live crash.
- The cap is a Linux feature. If the referee laptop runs Windows, use WSL or a Docker memory limit with swap disabled, and test this in the first week.

**3. Predict cost, then measure it (first of the three to cut).** The write-up predicts time per token from bytes read divided by disk speed and lands within 2% on three of four rows. Ours: predict each device's seconds and bytes per round from forward passes × measured time per pass, plus adapter bytes ÷ measured link speed, and print predicted next to measured in the cost table. Where they disagree by more than about 10%, find out why before presenting.

Smaller habits from the same source, adopted without new work items:
- **Noise floor.** Run one configuration twice with the same seed and report the spread; claim nothing smaller than it. The engine's own spread was 33%, and it declined to claim a 5% gain inside that.
- **Quiet machine.** Stop background updaters and other heavy processes before timing anything.
- **Small exact check first.** Before any long run, test the mixing program on a hand-made score table with a known answer, and check our FedAvg against HO-FL's on one seed.
- **Replay from logs.** The audit log stores each round's full score table, so any round's mixing weights can be recomputed offline. The finals demo replays logged runs this way.

One finding from the related search that confirms call 4 in §7: the 4-bit library used in simulation targets GPUs and was measured slower than full precision in one controlled test, so 4-bit is a memory saving, not a speed-up, and the cost table must not imply otherwise.

### 5.2 Stretch: weak devices also propose (the B piece)

Gated on the pilot passing (§6).

Each round, the inference-only devices jointly build one extra proposal, P_w:

1. The server broadcasts a seed. Every device derives the same m directions in LoRA-B space from it. Half come from a *direction bank* (recent trainer proposals, orthonormalised); half are fresh random directions.
2. Each inference-only device measures its loss a small step forward and backward along each direction on a *probe batch*: 2m forward passes, m numbers uploaded.
3. The server averages those numbers across the inference-only devices, forms P_w as the matching combination of the directions, and rescales it to the median proposal norm like any other proposal.
4. P_w enters Score and Mix as proposal K+1. Devices score it on their validation batch, which is disjoint from the probe batch. If P_w is noise, the referees give it zero weight.

Why this shape: plain zeroth-order training is noisy because it searches over 100,000 weights. Here the search is over m directions, half of which are already known to be useful, and a bad result cannot hurt because it must still pass the referees.

Reported for this piece (not part of the committed claim): P_w's share of applied updates per round, and worst-device loss with and without P_w on the hard split.

## 6. Order of work and gates

| Dates | Work |
|---|---|
| 21–25 Nov | Minimum viable: 5 nodes, FFA-LoRA in Flower, FedAvg-LoRA baseline, referee mixing, per-device curves. Also in this window: the referee-agreement check (§5.1b item 1) and a first test of the memory cap on the referee laptop |
| 26–28 Nov | 5-seed pilot on seeds outside the main ten. **Gate:** continue only if referee mixing wins ≥ 4 of 5 against both uniform mixing and the no-inference-only-rows program; otherwise the pre-declared switch to superquantile aggregation |
| by 1 Dec | Midway report: minimum viable result, pilot outcome, revised dates, §5.2 named as a stretch |
| 2–6 Dec | Main experiment (8 nodes, 10 paired seeds), baselines, dropout 0–50% |
| 5–9 Dec | §5.2 weak-device proposal, hard split, lying-referee test |
| 9–12 Dec | Ablations, cost table, real-device referee, 20 Newsgroups if time allows |
| 12–14 Dec | Freeze; slides; rehearse; record the fallback demo |

**Pilot definition (fixed before any run).** The pilot runs on the 8-node setup (4 + 4), not the 5-node demo, because with 2 trainers the mixing step is too small to test fairly. The 8-node configuration is therefore part of the first week's build. A seed is a *win* if referee mixing's worst-device test loss, taken over all 8 devices on the split no referee scores and averaged over the last 3 rounds, is strictly lower than the other arm's. The main claim uses the same measure: at least 9 of 10 seeds are wins, and the 95% paired-bootstrap interval of the difference excludes zero.

**If the gate fails.** The fallback is superquantile aggregation over the trainers' updates, as declared. Referees stay in the system: their scoring path and the audit log are kept and used to report who the update helped, and all of §5.1 except the mixing program carries over. §5.2 is dropped. The 9-of-10 claim is then reported as not met, with the pilot data shown. Code is structured so the mixing rule is a swappable module.

**Finals demo.** The demo must run without venue internet: a short scaled-down run on whatever machine the team carries, plus a replay of logged full runs, plus the real CPU referee on a local network. This is its own build item, due before the 12 Dec freeze.

If time runs short, cut in this order: 20 Newsgroups, cost prediction (§5.1b item 3), verify step, clipping variant, §5.2, composability run, Zeno-style and BaFFLe-style ablations. Headline arms are never cut.

## 7. Calls made by Claude (not yet confirmed by the team)

1. **Zeroth-order baseline (settled 21 Nov).** HO-FL's code is released at https://github.com/HKU-WILL-Lab/HO-FL (linked from arXiv 2609.39074; checked 21 Nov). Use it as the headline zeroth-order baseline, as the abstract promised. Facts from its README that shape the build:
   - It supports `--model opt`, `--dataset ag_news` with Dirichlet partitions, and the methods `fedavg`, `fedprox`, `decomfl`, `hofl`. Confirm which OPT size `opt` means; if it is not OPT-125M, point it at OPT-125M with `--model-path`.
   - In HO-FL each device trains the bottom of the model with zeroth-order estimates and the top with backpropagation, with the boundary set by its memory. An inference-only device is the all-zeroth-order end of that range.
   - It needs a CUDA GPU with BF16 support, so run it on the RTX 40-series laptops, not on a Colab T4.
   - It is a standalone trainer, not a Flower app. For the headline comparison, run it as-is with our partitions (its `--manifest` option takes a partition file) and evaluate on our test split. The composability run needs its per-client updates exported into our mixing step, which is extra work and stays low in the cut order.
   - The repository shows no licence file. Run it as a baseline and cite it; do not copy its code into ours.
   - Its own `fedavg` and `fedprox` are a useful cross-check on our Flower baselines.
8. **Pilot on 8 nodes, win rule, seed tiers, fallback shape and cut order** as written in §5.1a and §6.
9. **Demo hardware (answered by the team, 21 Nov):** the team has RTX 40-series laptops and nothing else. One laptop runs the server and the trainers on its GPU. The real referee is a plain laptop with no GPU at all, if a teammate can bring one (the older and weaker, the better); the fallback is a second RTX laptop with its GPU hidden from the process. Either way it runs forward passes on CPU only. The two connect over a phone hotspot or a direct cable, with no venue internet. No extra hardware is bought; a Raspberry Pi or an old phone is used only if someone already owns one.
2. **Classification without a new head.** Score the label word with the language-model head, so the only trained weights are LoRA B.
3. **AAggFF runs over trainers only**, since inference-only devices have no update for it to weight.
4. **Real device runs unquantised or 8-bit on CPU**, because the 4-bit library used in simulation needs a GPU.
5. **m = 8 directions**, half from the bank, as the starting point for §5.2.
6. **Lying-referee defence is optional**, default off, because clipping works against protecting a real outlier device.
7. **Revised dates** in §6 replace the abstract's (minimum viable was due 17 Nov).

## 8. Left to the builder

- Repository layout, config format, logging and plotting code.
- LoRA rank, target modules, learning rates, local steps, rounds, batch sizes, probe step size.
- Choice of LP solver and how the worst-quarter objective is encoded.
- How the direction bank is stored and refreshed.
- Prompt template and label words for each dataset.
- How dropout and rejoin are scheduled in Flower.
