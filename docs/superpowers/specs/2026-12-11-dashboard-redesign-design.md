# Dashboard redesign for the finals, with scripted dropout

Date: 2026-12-11. Finals: 15-18 Dec 2026 at IIT Bombay (4 days away). Status: design, awaiting approval.

## Intent

The finals panel (Optiver judges and IIT Bombay professors) scores a presentation plus a live demo of
working code. The demo dashboard (`scripts/dashboard.py` + `scripts/dashboard.html`) is where the
judges see the system work. The goal of the redesign is marks: every screen the judges see should
answer something they score, in a look that matches the redesigned pitch deck, and nothing on it may
overstate the results (the panel includes professors; overselling costs Technical Soundness).

Judging lens (`HACKATHON_INFO.md` section 7, Round 1 rubric assumed to carry over): Technical
Soundness 25%, Problem Understanding 20%, Innovation 20%, Impact & Rigour of Evaluation 15%,
Clarity 10%, Team 10%. Finals checklist: (1) live demo of heterogeneous nodes converging,
(2) worst-device loss against FedAvg/uniform with seed intervals, (3) the 60%-data device not
dominating, (4) a dropout run (stretch).

## Decisions taken with the user

- **Use:** both a presenter-driven guided demo (projector) and an evidence view judges can explore.
- **Palette:** A, "Research Lab" from the ui-ux-pro-max colour data, the same as the deck:
  background `#F8FAFC`, ink `#0F172A`, navy `#1E3A5F`, slate `#475569`, border `#CBD5E1`, panel
  `#E9EEF5`, grey `#94A3B8`, gold `#A16207` (accent text), amber `#D97706` (ours / referees),
  red `#B42318` with `#FDF1F0` (worst-off, failure, hurts). Trainers navy, referees amber,
  helps a muted teal-green, hurts red.
- **Content:** six guided beats and an evidence tab, as mocked up (`.superpowers/brainstorm/.../structure.html`).
- **Dropout:** approach A, a scripted outage in the simulation engine (see below), built so random
  dropout (Round 1's stretch wording) can be added later without redesign.

## Approaches considered for dropout

| | Approach | Trade-off | Chosen |
|---|---|---|---|
| A | Scripted outage: named devices offline for named rounds | Deterministic, narratable, simple to test; a demonstration, not an experiment | **Yes** |
| B | Random per-round dropout probability, own RNG | Matches Round 1 stretch wording; beat 5 unpredictable; needs a seed sweep to claim anything, no GPU time before the finals | Later |
| C | Both, one per-round absence schedule filled by script or draw | Most complete; about half a day more testing | No |

## Goals

1. `run.py` can take devices offline for chosen rounds; the run carries on and the device rejoins.
2. Two recorded demo runs with the same outage: ours and FedAvg, same seed.
3. Dashboard restyled in palette A with three modes: Guided demo, Explore (today's live view), Evidence.
4. The six guided beats, each mapped to a judged item.
5. An evidence view built from the committed summaries, not screenshots.

## Non-goals

- Random dropout (B), dropout sweeps, or any new result claim about dropout.
- Changes to the Flower app (its nodes already drop out for real).
- Changes to any published number, summary file or figure.
- A JavaScript build step or framework: the page stays one HTML file served by the stdlib server.

## Anti-goals (would be a failure even if it works)

- Any number on screen that is not read from run files or committed summaries.
- Wording that implies we beat FedAvg on worst-device loss, or hides that the Round 1 claim was not met.
- A run with dropout off that is not byte-identical to before (breaks `tests/test_golden.py` and the
  reproduction of `docs/midway/*_summary.json`).
- A demo that only works with a live GPU run or with internet access (the venue may have neither).

## Constraints

- Engine changes decide results. `run.py` has no dirty-tree guard (only `main_experiment.py` and
  `pilot.py` refuse uncommitted changes), so: commit Part 1 before making the demo runs, and record
  the commit (`git rev-parse HEAD`, plus `git status --porcelain` empty) in a `provenance.txt` in each
  demo run folder by hand. `run.py` is not changed for this.
- Reproducibility: the new config field is omitted from `config.json` when off (as `mu` is), and the
  outage uses no random numbers, so the round RNG stream is unchanged.
- `run.py` builds flags from `RunConfig` fields and supports `int`, `float`, `str` (and the
  `local_steps` list special case), so the schedule is a `str` field.
- The page works offline: no CDN scripts or web fonts. Fonts: `"IBM Plex Sans", system-ui, sans-serif`
  (and Plex Serif / Plex Mono equivalents); Plex is used when installed, the system font otherwise.
- Timing: GPU run about 40 s per round (RTX 4060 laptop); CPU fp32 about 15-20 min per round.

## Part 1: scripted dropout in the engine

**Config.** New `RunConfig` field `drop: str = ""`. Format: comma-separated `DEVICE:FIRST-LAST`
entries, devices numbered **1..N as on the dashboard** (device 1 holds 60% of the data), rounds
inclusive, for example `--drop 6:8-12` or `--drop 6:8-12,2:15-16`. A single round is `6:9`.
`as_dict` omits `drop` when it is `""`. Parsed once into a per-round set of absent 0-based device
indices by a pure function (for example `referee.config.parse_drop(s, n_devices, rounds)`).

**Validation (raise `ValueError` with the offending entry):** device in 1..N; 2 <= FIRST <= LAST <=
`rounds` (a simple rule that keeps the starting round complete; the monitor reference itself comes
from `monitor_reference` at b_0 before round 1, engine.py `run`); no round may leave zero trainers
present.

**Behaviour in `run_round` for an absent device:**
- an absent trainer does not propose (it is not in `raw`/`owner` that round);
- an absent device does not score: its row is `None`, which `server_mix` already handles (absent row
  filled with the worst score any present device gave; `present` recorded in the audit);
- the round's random draws (`draw_round`) are still made for every device, so the RNG stream, and
  therefore every other device's batches, are identical to the run without the outage;
- verify and realised gains treat an absent device as `server_mix` and `verify_gain` already do for a
  `None` row (no gain recorded for it that round);
- test-set evaluation in `log_metrics` still covers all devices. Every device is evaluated with the
  one shared model at B, so an outage shows up only through the shared model: a missing trainer's
  update is absent from the mix; a missing referee changes the mix only through its filled row (and
  not at all under FedAvg, whose weights depend only on proposers' data sizes, arms.py).

**Tests (pytest, tiny model, no GPU):** parsing and every validation rule; `drop=""` gives a
config.json and run outputs identical to today (golden test still passes); an absent trainer
proposes nothing that round and returns the next; an absent device's audit `present` entry is false
for exactly the scheduled rounds; with an outage, the other devices' drawn batch indices equal
those of the same run without it; `run.py --drop` reaches the config.

## Part 2: the demo runs

After Part 1 is committed, on the GPU laptop:

- `demo_drop`: `--arm superquantile_referee --seed 201 --n-trainers 4 --n-infer-only 4 --rounds 15
  --score-batch 256 --drop 3:6-9` (about 10 minutes).
- `demo_drop_fedavg`: the same with `--arm fedavg`.

**Decided with the user: the outage is a training site, not a referee.** Device 3 is a trainer (a
regional hub in the bank story): its update is really missing for rounds 6-9, the other sites carry
on, and it rejoins in round 10. The claim beat 5 makes is the problem statement's requirement 2,
"training stays stable when devices drop out", not that the offline device falls behind. The
device and rounds above are the starting point; the builder may move the outage to another trainer
(not device 1) or other rounds if the first run shows nothing readable, and says so. Seed 201 is a
development seed fixed before this work and is not changed to get a nicer picture. Both run folders
are copied to the CPU laptop as the backup.

## Part 3: the dashboard

### Modes

A mode switch in the header: **Guided demo**, **Explore**, **Evidence**. The URL keeps today's
parameters (`?run=&compare=&story=bank`) and adds `mode=guided|explore|evidence` and `beat=1..6`.
Bank story mode keeps working in every mode (labels only).

### Guided demo (projector, presenter-driven)

Large type, one panel per beat, a step bar (`1 Setup · 2 Judge · 3 Mix · 4 Converge · 5 Dropout ·
6 Evidence`), a one-line serif headline, a one-sentence caption and one amber "What to see" callout.
Keys: Space or → next, ← back, 1-6 jump, Esc to Explore. Defaults to `run=demo_drop` and
`compare=demo_drop_fedavg` when those exist, otherwise the run selected in Explore.

| Beat | Shows | Round shown | Judged item |
|---|---|---|---|
| 1 Setup | the 8 devices with roles and data share (device 1 = 60%) | 0 | MV: heterogeneous nodes; Problem |
| 2 Judge | the score table, referees' rows emphasised, weights row | last round | Innovation |
| 3 Mix | weight per trainer over all rounds (stacked bars), device 1 highlighted; headline "The 60% device earns its weight, in the open" (never "does not dominate": it gets about 82%) | all rounds | Requirement 3: cannot dominate quietly |
| 4 Converge | every device's accuracy over rounds, worst-off loss with the FedAvg run dashed, labelled "one demo seed; the 10-seed comparison is in Evidence"; the message is that everything converges, not that ours wins | all rounds | MV: convergence; stretch: vs averaging |
| 5 Dropout | headline "A training site drops out, and training stays stable"; the offline trainer greyed in the cards and as a column in the score table (no update that round), its weight 0 in the weights row, the worst-off loss curve with the outage rounds shaded | the first outage round, then step through it | Requirement 2 / stretch: dropout |
| 6 Evidence | hands over to the Evidence view | - | Rigour; Soundness |

Beat headlines and captions live in the existing `TEXT` table (plain and bank variants). If the run
has no outage, beat 5 says so plainly instead of drawing an empty panel.

### Evidence (judges can explore)

Built from `docs/midway/main_summary.json`, `docs/midway/extra_summary.json` and
`docs/pitch/deck_numbers.json`, served by a new read-only endpoint (for example `/api/summary`), and
drawn as inline SVG (no chart library):

- worst-device loss by method, 10 seed dots each, means marked, ours amber; FedAvg's lower mean
  stated in text;
- the paired table (ours against each method: seeds where ours is lower, mean difference, 95%
  interval), the superquantile row highlighted, with the "not corrected for 8 comparisons" note;
- weight on the 60% device by method, with the one-line reason it is earned;
- the Round 1 claim box: what was met and what was not.

The numbers match the deck (slides 9-11): both read the same files. The wording (claim box, paired
row labels, the "not corrected for 8 comparisons" note) lives in `docs/pitch/build_pitch_deck.py`,
not in the summaries; the dashboard copies it, with a comment naming that source, so a later edit
to one is easy to mirror in the other.

### Explore

Today's live view (run picker, compare, follow live, replay, the three step cards, device cards,
score table, curves) restyled in palette A. Absent devices are greyed and labelled, as in beat 5.

### Server

`load_state` already returns `present` per round; add nothing the page does not use. New endpoint
for the summaries; same path-safety rules as `/api/state` and `/figures/` (`resolve_run`,
`resolve_figure`). Tests in
`tests/test_dashboard.py` for the endpoint and for an absent device in `load_state`.

## Left to the builder

- Exact layout, spacing and type sizes within palette A, readable from the back of a room at 1080p.
- The outage device and rounds for the demo runs (Part 2).
- Whether the Evidence charts are one scrolling page or sub-tabs.
- Retaking `docs/pitch/dashboard_bank_story.png` for deck slide 12 once the page is restyled.

## Decided with the user after review

- Beat 5 uses a trainer outage (device 3, rounds 6-9) and claims stability, not a falling curve.
- Beat 4 compares against FedAvg on seed 201 as it comes, labelled as one demo seed.

## Calls made without the user (check these)

- Device numbers in `--drop` are 1-based, as on the dashboard and in the bank story.
- Nobody may be offline in round 1; at least one trainer must be present every round.
- The offline device's test accuracy is still measured and shown (with the shared model).
- No dirty-tree guard is added to `run.py`; the demo runs get a hand-written `provenance.txt`.
- Beat 3 uses the deck's "earns its weight, in the open" line.
- The guided demo plays the recorded `demo_drop` run by default rather than a live run, because a
  6-beat story with an outage needs about 10 rounds and a live GPU run takes about 40 s per round.
- Evidence charts are drawn in the page from the summary JSON rather than shown as the PNG figures.
