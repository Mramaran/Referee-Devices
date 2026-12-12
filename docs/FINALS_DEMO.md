# Finals demo: commands and run order

For the presentation you need only two things: the slides (`docs/pitch/pitch_deck.pdf`) and the
dashboard in **Guided demo** mode. Everything below runs offline. The three demo runs are already
recorded in `runs/`, so no GPU is needed on the day.

What to say (problem, solution, results, each dashboard beat): [`PRESENTER_GUIDE.md`](PRESENTER_GUIDE.md).
Speaker script, likely judge questions and prep are in `docs/pitch/pitch_deck_notes.pdf`: keep it on a
phone or printed, never on the projector.

Run every command from the repo root:

```bash
cd "/home/mrmaran/mrmaran/Hacakthon/TechFest IIT/Perceptron"
```

## 1. Start the dashboard

```bash
.venv/bin/python scripts/dashboard.py
```

Leave this terminal open. Ctrl+C stops it.

## 2. Open the guided demo

In a browser, open:

http://127.0.0.1:8765/?mode=guided&story=bank

It loads `demo_drop` (our method, device 3 offline in rounds 6-9) and compares it with
`demo_drop_fedavg` (FedAvg, same seed, same outage). Leave out `&story=bank` for plain device labels.

Press F11 for full screen on the projector.

## 3. Keys during the demo

| Key | Does |
|---|---|
| Space or → | next beat |
| ← | previous beat |
| 1-6 | jump to a beat |
| ↑ / ↓ | in beat 5, step through the outage rounds |
| Esc | switch to Explore (round-by-round view) |

## 4. The six beats

| Beat | Shows | What judges should take away |
|---|---|---|
| 1 Setup | 8 sites: 4 train, 4 can only judge; head office holds 60% of the data | Different hardware, different data |
| 2 Judge | Every site scores every update; the bottom row is the weights | Sites that cannot train still have a say |
| 3 Mix | The weight each training site got, every round | The 60% site earns its weight, in the open |
| 4 Converge | Every site's accuracy, and the worst-off loss with FedAvg dashed | Everything converges; one seed is a demo, not a result |
| 5 Dropout | A regional hub offline for rounds 6-9 | It rejoins; the others carry on |
| 6 Evidence | 10 seeds x 5 methods, the same numbers as slides 9-11 | The honest result, including what was not met |

Things to say carefully, because judges may ask:

- **Do not claim we beat FedAvg** on worst-device loss. FedAvg has the lowest mean (beat 6, slide 9).
- **Beat 3:** head office gets 100% of the weight in 13 of 15 rounds of this run. It earns that
  weight: in rounds 8 and 13 the other sites measured that its update did not help them most,
  and its weight dropped.
- **Beat 5, the round-8 jump:** the control run without an outage (`demo_nodrop`, same seed) jumps
  in round 8 too (0.764 against 0.698 with the outage). The jump comes from that round's mix, not
  from the dropout. Outside round 8 the two runs stay within 0.003 of each other.

## 5. If something goes wrong

**"Address already in use"**: another copy of the dashboard is running. Stop it, or use another port:

```bash
.venv/bin/python scripts/dashboard.py --port 8766
```

Then open http://127.0.0.1:8766/?mode=guided&story=bank

**"No runs yet" or an empty beat**: the run folders are missing from `runs/`. Copy them in (step 6).

**Other views**: the buttons at the top switch to Explore (any run, round by round, with
Replay) and Evidence (the 10-seed results alone): http://127.0.0.1:8765/?mode=evidence

## 6. Backup laptop (CPU only)

The run folders are git-ignored, so a fresh clone does not have them. Copy all three from this
machine. Replace `user@backup-laptop` and the path with the real ones:

```bash
scp -r runs/demo_drop runs/demo_drop_fedavg runs/demo_nodrop user@backup-laptop:"/path/to/Perceptron/runs/"
```

A USB stick works too: copy the three folders into `runs/` on the backup laptop. Then run steps 1-2
there. Also copy `docs/pitch/pitch_deck.pdf` and `docs/pitch/pitch_deck_notes.pdf` to the stick.

## 7. Recording the demo runs again (GPU only, not needed on the day)

About 12 minutes each on the RTX 4060 laptop. A run refuses to overwrite an existing folder, so
rename the old ones first.

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name demo_drop --seed 201 --arm superquantile_referee --n-trainers 4 --n-infer-only 4 --rounds 15 --score-batch 256 --drop 3:6-9
```

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name demo_drop_fedavg --seed 201 --arm fedavg --n-trainers 4 --n-infer-only 4 --rounds 15 --score-batch 256 --drop 3:6-9
```

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name demo_nodrop --seed 201 --arm superquantile_referee --n-trainers 4 --n-infer-only 4 --rounds 15 --score-batch 256
```

## 8. Optional: a live run during the demo (GPU only)

If the judges want to see training happen, start a short run in a second terminal while the
dashboard is open. About 40 seconds per round:

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name jury_live --seed 200 --arm superquantile_referee --n-trainers 4 --n-infer-only 4 --rounds 5 --score-batch 256
```

In the dashboard, click **Explore**, pick `jury_live` under **Run**, and keep **Follow live** on.
Use a new `--name` each time; seeds 200 and 201 are the only ones allowed for demo runs.
