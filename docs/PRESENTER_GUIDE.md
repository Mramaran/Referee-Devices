# Presenter guide: Referee Devices (Perceptron Hackathon finals, IIT Bombay)

Team **Ember Syndicate** (TM-23743020186). Round 1: 4.8/5, 5th in Theme 1, shortlisted for the finals.

Sources for everything below: `HACKATHON_INFO.md`, `docs/midway/notes.md`, `docs/FINALS_DEMO.md`,
`scripts/dashboard.html`. Commands to run the demo are in [`FINALS_DEMO.md`](FINALS_DEMO.md).

---

## 1. The problem statement

**High school version:** A bank wants one AI model that sorts customer messages. The messages are
spread across 8 branches, and privacy rules mean no branch can send its raw messages anywhere. Some
branches have powerful computers and some have only a basic PC. The goal is to train one shared model
together without moving the data. Three things are hard:

1. The weak PCs should still help, not just sit there.
2. If a branch goes offline in the middle, training shouldn't fall apart.
3. Head office has 60% of the data, so it could quietly control the model and make it bad for the
   small branches.

**Technical version:** Theme 1, Problem 1: *Cheap Fine-Tuning Across Weak, Scattered Devices*. It asks
for federated, parameter-efficient fine-tuning that meets three conditions: low-power devices
contribute meaningfully, training stays stable under dropout, and no single data-rich client dominates.

- **Minimum viable:** 3–5 simulated nodes with different data splits and compute budgets, plus proof
  that the model converges.
- **Stretch goals:** dropout in the middle of training, and a smarter aggregation method compared
  against plain averaging.

## 2. Our solution: "Referee Devices"

**High school version:** Think of a cooking contest. Only 4 branches can cook (train the model). The
other 4 can't cook, but they can **taste**. Each round, every cook brings a dish (a model update).
Every branch tastes every dish *on its own data* and reports how much it helped. The final recipe
mixes the dishes, and the mix leans towards whatever helps the **worst-off branches** the most. Head
office doesn't get a bigger vote for being big. It only gets weight when everyone's taste test shows
its update actually helps.

**Technical version:**

- **Model and data:** OPT-125M with LoRA (PEFT), running in Flower, on AG News. The data is split
  unevenly between devices (a Dirichlet label split), and device 0 holds 60% of it.
- **Setup:** 8 devices. 4 trainers and 4 inference-only "referees" that run a 4-bit quantized copy of
  the model.
- **FFA-LoRA:** LoRA's **A** matrix stays frozen at a shared starting value and only **B** is trained.
  Because of that, mixing B matrices mixes the actual weight updates exactly.
- **Each round has four steps:**
  1. **Propose:** each trainer uploads its B. Every update is rescaled to the median update size, so
     no single update dominates just by being larger.
  2. **Score:** every device runs forward passes only (no backprop, so it's cheap enough for weak
     hardware). It measures how much each proposal lowers its own validation loss, with a standard
     error.
  3. **Mix:** a small optimisation chooses the weights. It minimises the loss of the worst-off quarter
     of devices (the superquantile, also called CVaR) plus the mean loss, and it discounts each gain
     by one standard error.
  4. **Audit:** every weight, score and prediction is logged.
- **Rigour (our strongest selling point):** we declared a pivot rule in advance. The 5-seed pilot of
  the original method failed that gate, so we switched to the declared fallback, *superquantile +
  referee scores*. We then ran 10 paired seeds × 9 methods (100+ runs, each about 20 minutes on an
  RTX 4060), with 95% bootstrap intervals.

## 3. The honest results (know these numbers by heart)

Measure: worst-device test loss over all 8 devices, mean of the last 3 rounds, paired by seed.

| Compared with | Ours better on | Note |
|---|---|---|
| Superquantile **without** referee scores | **7 of 10 seeds** | Shows the weak devices' votes help. This is our core claim. |
| Trainers-only scoring | 6 of 10 | Adding the weak devices helps |
| Uniform averaging | 5 of 10 | |
| **FedAvg** | 4 of 10 | **FedAvg wins on mean worst-device loss** (0.435 vs our 0.464) |
| Accuracy | 89.23% vs FedAvg 89.58% | Within 0.36 points |

- Our method never stalled: all 30 rounds applied an update in every run. Dropout is handled: the
  offline device gets weight 0, the others carry on, and it rejoins afterwards.
- **Our Round 1 claim (beating the others in 9 of 10 seeds) was not met.** The dashboard and slides
  already say this openly.
- **Do not say we beat FedAvg. Also do not say "head office doesn't dominate".** Head office gets 82%
  of the weight under our method and 80% under FedAvg. The defensible claim is that its weight is
  **earned and auditable**: it is measured every round, and it dropped in the rounds where other
  devices showed its update didn't help them.

## 4. How we're different from other teams

1. **Weak devices actually contribute.** Most federated learning approaches drop devices that can't
   train, or make them train badly. Ours turns them into **judges** that need only cheap 4-bit forward
   passes, and their votes measurably improve results (the 7/10 above).
2. **Fairness target.** We optimise for the **worst-off device**, not the average. That directly
   answers "one data-rich device can't dominate".
3. **Weights are measured, not assumed.** FedAvg weights by data size, which is a guess. Ours weights
   by measured benefit, and every decision is in an audit log.
4. **Scientific honesty.** We declared the rules before running anything, followed the pivot rule when
   the pilot failed, ran paired seeds with confidence intervals, and have a slide on the claim we
   didn't meet. Judges from Optiver and IIT Bombay professors value this a lot, and most hackathon
   teams show one lucky run.
5. **We cover the whole brief:** the minimum viable scope plus both stretch goals (dropout and a
   smarter aggregation compared against averaging), all working live.

## 5. The dashboard, component by component

Start it with `.venv/bin/python scripts/dashboard.py`, then open
`http://127.0.0.1:8765/?mode=guided&story=bank`.

The page has three modes, chosen with buttons at the top:

- **Guided demo:** the 6 beats below.
- **Explore:** any run, round by round, with Replay and a live view.
- **Evidence:** the 10-seed results.

The **Bank story** button only renames the devices as bank branches; every number stays the same.

| Beat | What's on screen | Simple explanation | What to say technically |
|---|---|---|---|
| **1 Setup** | 8 branches: 4 train, 4 judge; head office holds 60% | Different computers, different data | Unbalanced Dirichlet split, 4 LoRA trainers plus 4 referees running a 4-bit copy |
| **2 Judge** | **Score table**: rows are branches, columns are updates, each cell is the improvement that branch measured. Bottom row is the final weights | Everyone tastes every dish | Each device reports how much each proposal lowers its own validation loss, with a standard error. The amber referee rows set the weights. |
| **3 Mix** | Weight each training site got, per round | Head office's weight goes up and down based on votes | Weights come from the worst-quarter optimisation, not from data size. Head office dropped in rounds 8 and 13. |
| **4 Converge** | Accuracy of all 8 branches, and worst-branch loss with FedAvg dashed | Everyone gets better together | Meets the minimum viable requirement. Say clearly that one seed is a demo, not a result. |
| **5 Dropout** | A hub offline in rounds 6–9 (shaded), its column reads "offline", weight 0 | A branch loses internet, training keeps going | Stretch goal 1. If asked about the jump in round 8: the run without an outage jumps there too, so it comes from that round's mix, not the dropout. |
| **6 Evidence** | Worst-device loss by method, paired comparison per seed, weight on head office, and a "Round 1 claim, honestly" panel | Here's the real scoreboard over 10 tries | Stretch goal 2. 10 seeds × 5 methods, 95% intervals, including what wasn't met. |

**Keys:**

| Key | Does |
|---|---|
| Space or → | Next beat |
| ← | Previous beat |
| 1–6 | Jump to a beat |
| ↑ / ↓ | In beat 5, step through the outage rounds |
| Esc | Switch to Explore |
| F11 | Full screen |

## 6. Screen walkthrough: what is on the UI and what to say

### The top bar (always visible)

- **"Referee Devices"** is the project name.
- **Guided demo / Explore / Evidence** are three views. Use Guided demo for the presentation.
- **Run** is which recorded training run is shown. **Compare with** is a second run shown as a dashed
  line (FedAvg). See "The Run and Compare with dropdowns" below.
- **Status pill** shows whether the run is finished or live.
- **Bank story** relabels the devices as bank branches. Say: *"Only the names change. Every number is
  from a real run."*
- **Right side** shows the run's settings (number of devices, rounds).

### The Run and Compare with dropdowns

The top bar shows **Run: `demo_drop`** and **Compare with: `demo_drop_fedavg`**. These choose which
recorded runs are on screen.

| Name | What it is | Where it shows |
|---|---|---|
| `demo_drop` | **Our method.** 8 branches, 15 rounds; one regional hub (device 3) goes offline in rounds 6 to 9 | Everything on the page: score table, weights, accuracy lines |
| `demo_drop_fedavg` | **Plain FedAvg** with the same data, the same seed and the same outage | The **dashed line** on the worst-off loss chart |
| `demo_nodrop` | Our method with **no outage** (not shown in the demo) | Only as backup: it proves the round-8 jump is not caused by the dropout |

If a judge asks, say: *"The top run is ours with a hub going offline. The dashed line is FedAvg with
the same data and the same outage, so it's a fair side-by-side."*

You don't need to touch these dropdowns: the guided demo link selects both automatically.

### Guided demo (the main presentation, 6 steps)

Across the top is a **step bar** with Setup, Judge, Mix, Converge, Dropout and Evidence. Each step has
a heading, one line of explanation, and a highlighted box that tells you the takeaway. **You can read
that box out loud.**

1. **Setup.** Point at the 8 sites. Say: *"8 bank branches. Head office and 3 hubs have GPUs and can
   train. 4 small branches only have a basic PC, so they can't train, but they can judge. Head office
   has 60% of the data."*

2. **Judge: the score table.** This is the most important screen.
   - Each **row** is a branch (the one doing the judging) and each **column** is one training site's
     update.
   - **Green** cells mean the update helps that branch and **red** cells mean it hurts. **"own"**
     means a site doesn't score its own update.
   - The **amber rows** are the small branches that can't train.
   - The **bottom row** is the final weight each update gets.
   - Say: *"Even branches that can't train vote on every update, and those votes decide the mix."*

3. **Mix.** A chart of the weight each training site got in every round.
   - Say: *"Head office got most of the weight, but it earned it. In rounds 8 and 13 the other
     branches measured that its update wasn't the best for them, so its weight dropped. It's never
     given weight just for being big."*

4. **Converge.** Accuracy lines for all 8 branches go up. The worst-branch loss goes down, with FedAvg
   shown dashed.
   - Say: *"Everyone improves, including the small branches. This is one example run. The real proof
     is in step 6."*

5. **Dropout.** One hub goes offline in rounds 6 to 9 (the shaded area) and its column says
   **"offline"** with weight 0. Press **↑/↓** to step through those rounds.
   - Say: *"A hub loses its connection, training carries on, and it rejoins afterwards."*
   - If they ask about the jump in round 8, say: *"The run without any outage jumps in round 8 too,
     so it comes from that round's mix, not from the dropout."*

6. **Evidence.** Four panels from the 10-seed experiment:
   - **Worst-device loss by method:** dots per seed, so all 10 tries are visible.
   - **Ours vs each method, paired by seed:** above zero means we were better on that seed.
   - **Weight on head office:** compares how much weight the 60% site gets under each method.
   - **Round 1 claim, honestly:** says we didn't meet the 9-of-10 target.
   - Say: *"10 seeds, 5 methods. FedAvg still has the lowest average worst-branch loss. But the small
     branches' votes make our method better than the same method without them in 7 of 10 seeds. We
     show what didn't work too."*

### Explore (only if judges want to dig in; press Esc)

- **Banner and 3 step boxes:** "Trainers propose, Every device scores, Mixer protects the worst-off".
  This is the method in one line.
- **Round slider:** drag it to move through the rounds. **Replay** animates the run from the start.
  **Follow live** jumps to each new round as a live run writes it.
- **Devices panel:** each device's accuracy. **Red "WORST-OFF"** marks the worst branch and **grey**
  marks an offline one.
- **Score table:** the same table as step 2, for any round you pick.
- **Two charts:** the worst-device loss over rounds (lower is better) and accuracy over rounds (the
  thick line is the average, the thin line is the worst device).

### The three sentences to remember

1. *"Weak devices can't train, but they can judge, and their votes decide the mix."*
2. *"We protect the worst-off branch, not just the average."*
3. *"Every number is from real runs, 10 seeds, and we show where FedAvg still beats us."*

## 7. The slide deck (15 slides)

Project `docs/pitch/pitch_deck.pdf`. The speaker script with timings (about 8 minutes plus the demo),
likely judge questions and prep are in `docs/pitch/pitch_deck_notes.pdf`, which is never shown.
Rebuild both with `.venv/bin/python docs/pitch/build_pitch_deck.py`.

| # | Slide | Its job |
|---|---|---|
| 1 | Title | Name and one line: devices too weak to train can still judge |
| 2 | Problem | Weak devices left out, data-rich device wins; our setup: 8 devices, 4 cannot train, one has 60% |
| 3 | Key insight | Training is expensive, judging is cheap |
| 4 | How it works | Architecture: server, 4 trainers, 4 referees, the 4 numbered messages; Flower app, runs simulated on one GPU |
| 5 | What we built | LoRA-B only, 4-bit referees, the heterogeneity, dropout rule, 9 methods, reproducibility |
| 6 | What is new | Table against FedAvg/FedProx, FedMGDA+, Superquantile FL, FedFomo, Zeno++, BaFFLe |
| 7 | Rigour | The first idea failed 0 of 5; the declared fallback |
| 8 | Converges | The minimum viable result: worst-off loss 1.30 → 0.45, accuracy 59% → 89.5% |
| 9 | Main result | 10 seeds x 5 methods; FedAvg has the lowest mean; Round 1 claim not met |
| 10 | What holds | Weak devices' scores beat superquantile without them on 7 of 10 seeds |
| 11 | Audit | 60% device gets 82%, like FedAvg, but earned: 0 weight in 42 of 300 rounds |
| 12 | Live demo | Switch to the dashboard |
| 13 | The brief | Every requirement with Met / Partly and the slide that shows it |
| 14 | Limits | What we do not claim |
| 15 | Impact | Why it matters, closing line |

Two facts to say exactly as written: in the 10-seed runs **78 of 80** device-runs ended with a lower
loss (not "all"), and the runs are **simulated on one GPU** with the same round code as the Flower
app.

## 8. A one-line pitch to open with

> "Most federated learning ignores weak devices. We turned them into referees: they can't train, but
> they can judge, and their judgement measurably improves the shared model for the worst-off device.
> We'll show you the live system, then the 100-run evidence, including where FedAvg still beats us."

Being the team that is honest about where FedAvg wins and has 10 seeds of evidence is a real
advantage at finals. Practise the answers for beats 3 and 5, because those are where judges will
push hardest.
