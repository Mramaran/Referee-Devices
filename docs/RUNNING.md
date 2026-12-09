# How to run the project

New machine? Start with `docs/SETUP.md` (GPU and CPU-only setup, step by step).

A practical guide: set up a machine, check it, rebuild the published results from the run
folders, and rerun the experiments. For the why behind each experiment, read
`docs/midway/notes.md` (results and declared rules) and the specs in `docs/superpowers/specs/`.

What the project does: federated LoRA fine-tuning of `facebook/opt-125m` on AG News with 8
simulated devices (4 trainers, 4 inference-only). The inference-only devices score the
trainers' proposals, and a mixing program decides how much each proposal counts, aiming to
protect the worst-off device.

## 1. Requirements

- **Linux x86_64.** On Windows, use WSL (section 2.1). The lock file pins Linux wheels.
- **An NVIDIA GPU with a CUDA 13 driver** for real runs: `nvidia-smi` must show
  `CUDA Version: 13.x` or newer. The published runs used an RTX 4060 Laptop GPU (8 GB).
  Tests, summaries and figures need no GPU.
- **A full git clone**, not `--depth 1`. Several checks look up old commits (`8fb6017`).
  Fix a shallow clone with `git fetch --unshallow`.
- About 6 GB of disk for the environment, model and dataset cache.

## 2. Set up a machine

### 2.1 Windows only: WSL

In PowerShell (admin), if WSL is not installed:

```powershell
wsl --install -d Ubuntu
```

Then open the Ubuntu shell and work there. `nvidia-smi` inside WSL must show the GPU;
otherwise update the NVIDIA Windows driver. Keep the checkout in the Linux file system
(`~/...`) for speed; a Windows drive (`/mnt/e/...`) also works but is slower.

### 2.2 Clone and install

```bash
git clone https://github.com/Mramaran/perceptron-fl.git && cd perceptron-fl
curl -LsSf https://astral.sh/uv/install.sh | sh        # if uv is not installed
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
uv pip install --python .venv/bin/python --no-deps -e ".[dev]"
```

A CPU-only laptop (no NVIDIA GPU) needs the CPU install from `README.md` instead; it can
run tests and the Flower CPU referee, not the 4-bit experiments.

Every command below is run from the repository root, either with `.venv/bin/python` or
after `source .venv/bin/activate`.

### 2.3 Model and dataset cache (once, needs internet)

```bash
.venv/bin/python -c "from transformers import AutoTokenizer, AutoModelForCausalLM as M; \
AutoTokenizer.from_pretrained('facebook/opt-125m'); M.from_pretrained('facebook/opt-125m'); \
from referee.data import _hf_agnews; _hf_agnews()"
```

After that, run every experiment offline, so every machine uses the same cached dataset
version: prefix commands with `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`, as below.

## 3. Check the install

```bash
.venv/bin/python -m pytest -q
```

Expected: all pass (one test is skipped on machines other than the one that recorded the
golden fixture). Takes 2-5 minutes on CPU; no GPU or download needed.
`tests/test_golden.py` checks that the six original arms still compute exactly what they
computed at `8fb6017`; on another machine it records that commit in a temporary git
worktree and compares exactly, which is why it needs the full clone.

GPU check:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Expected: `2.15.0+cu132 True`.

## 4. Rebuild the published results (no GPU, minutes)

The numbers in `docs/midway/` come from run folders under `runs/`, which git ignores (they
are large). Get the folders from a teammate (`runs/main/`: 50 folders; `runs/extra/`: 44
folders; `runs/extra_dev/`: 6 folders), put them under `runs/` in your checkout, then:

```bash
.venv/bin/python scripts/main_experiment.py --summarize-only
.venv/bin/python scripts/extra_experiment.py --summarize-only
.venv/bin/python scripts/plot_main.py
.venv/bin/python scripts/plot_extra.py
```

- The summaries print the tables and write `runs/main/summary.json` and
  `runs/extra/summary.json`. They should equal `docs/midway/main_summary.json` and
  `docs/midway/extra_summary.json`.
- The plots write into `docs/midway/figures/` (overwriting the committed figures with
  identical ones). Use `--out <folder>` to write elsewhere.
- Both summaries refuse, with a list of reasons, if a run is missing, incomplete, from a
  dirty tree, on the wrong commit, or from different data, GPU or library versions than its
  published counterpart. Nothing is written when they refuse.

## 5. A quick real run (GPU, a few minutes)

To see the whole pipeline once on the real model, use a dev seed (200 or 201) and few rounds:

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name smoke --seed 200 \
    --arm superquantile_referee --n-trainers 4 --n-infer-only 4 --rounds 3 --score-batch 256
.venv/bin/python scripts/plot_curves.py runs/smoke
```

It writes `runs/smoke/` (config, data, metrics, audit log) and `runs/smoke/curves.png`.
`--arm` is one of `fedavg`, `uniform`, `referee`, `referee_trainers_only`,
`superquantile`, `superquantile_referee` (B), `vote_referee`, `fedmgda`, `fedprox` (the
last needs `--mu`). `python scripts/run.py --help` lists every setting.

**Seed tiers:** 200-201 for development and tuning, 100-104 for the pilot, 0-9 for the main
experiment. `run.py` refuses 0-9 and 100-104 (`seed 3 is reserved ...`) unless you pass
`--allow-reserved-seed`; don't, for anything you might report. The experiment scripts accept
only their own tier.

## 6. The experiments (GPU, hours)

A full run is 30 rounds of 8 devices: about 20-30 minutes on an RTX 4060 laptop. Each
script skips finished runs, so after a crash or interruption just run the same command
again (an unfinished run restarts from round 0). Run them with a clean tree: they record
the commit and refuse uncommitted changes in the code that decides the results.

| Experiment | Command | Runs | Time | Result |
|---|---|---|---|---|
| Pilot (done; seeds 100-104 are used up) | `scripts/pilot.py` | 15 | ~5-7 h | `docs/midway/pilot_summary.json` |
| Bake-off (dev seeds) | `scripts/bakeoff.py` | 6 | ~2 h | `docs/midway/bakeoff_summary.json` |
| Main experiment | `scripts/main_experiment.py --seeds ...` | 50 | ~17 h | `docs/midway/main_summary.json` |
| Extra arms | `scripts/extra_experiment.py ...` | 50 | ~17 h | `docs/midway/extra_summary.json` |

The published runs are the record. Rerunning an experiment does not replace them: use it to
check reproducibility, and write into a separate folder with `--out-dir`, e.g.
`--out-dir runs_rerun`, so your runs never mix with the published ones.

### 6.1 Main experiment (seeds 0-9, 5 arms)

All five arms of one seed must run on one machine. Split the seeds across machines, every
machine on the same commit:

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/main_experiment.py --seeds 0,1,2,3,4 2>&1 | tee -a runs/main_s0-4.log
```

When all 50 folders (`runs/main/<arm>_s<seed>/`) are on one machine:
`.venv/bin/python scripts/main_experiment.py --summarize-only`, then `scripts/plot_main.py`.

### 6.2 Extra arms (`sb64`, `vote_referee`, `fedmgda`, `fedprox`)

These compare four new arms with the published B and FedAvg runs, so the published
`runs/main/<arm>_s<seed>/` folders of the seeds you run must be present, and the machine
must match them in GPU model and library versions (and in hostname for seeds 0-4).

1. FedProx `mu` from the dev grid (6 runs, about 2-3 h). Already done; the result is
   committed in `docs/midway/fedprox_mu.json`:
   ```bash
   HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/extra_experiment.py --dev-grid 2>&1 | tee -a runs/extra_dev.log
   ```
2. Main seeds, split by seed across machines (canary reruns of B and FedAvg on seeds 0 and 5
   run first; they measure rerun noise):
   ```bash
   HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/extra_experiment.py --seeds 0,1,2,3,4 2>&1 | tee -a runs/extra_s0-4.log
   ```
3. With all 44 folders of `runs/extra/` on one machine: `--summarize-only`, then
   `scripts/plot_extra.py`.
4. A bug found in one new arm after its runs: fix and commit, then
   `--redo-arm <label> --seeds ...` on each machine. It moves the old runs to
   `runs/extra_void/` (never deletes them) and refuses unless the six original arms still
   compute exactly what they did at `8fb6017` on that machine.

### 6.3 Flower demo (5 nodes, and a real CPU referee on a second laptop)

Follow `scripts/flower_demo.md`. It covers the one-machine demo and the two-laptop setup,
including the SSH tunnel and its security steps.

## 7. Where things are

| Path | What |
|---|---|
| `referee/` | the round engine, arms, mixing program, scoring, data, model |
| `referee/flower_app/` | the Flower version of the same round |
| `scripts/` | one script per experiment, the summaries and the plots |
| `tests/` | CPU tests on a tiny model (`tests/golden/`: the frozen trace of the original arms) |
| `runs/` | run folders (git-ignored): `config.json`, `data.json`, `provenance.json`, `metrics.jsonl`, `audit.jsonl` |
| `docs/midway/notes.md` | every declared rule and every result, in order |
| `docs/midway/*_summary.json`, `docs/midway/figures/` | the committed results and figures |

## 8. Troubleshooting

| Message or symptom | Cause and fix |
|---|---|
| `torch.cuda.is_available()` is False | Driver older than CUDA 13. Update the NVIDIA driver (on WSL: the Windows driver). |
| `refusing to run: uncommitted changes ...` | A file that decides results is edited. Commit it (on a branch) or `git checkout -- <file>`. |
| `refusing: these seeds cannot run here ... not complete on this machine` | The published `runs/main/` folders of those seeds are missing. Copy them in, keeping the folder names. |
| `refusing: ... hostname/gpu/torch differs` | This machine does not match the published runs of that seed. Run those seeds on the matching machine. |
| `refusing seeds ...` or `seed ... is reserved` | Seed from the wrong tier (dev 200-201, pilot 100-104, main 0-9). |
| `... differs from the declared config` (or `the main-experiment config`, `the frozen pilot config`) | An existing run folder was made with other settings. Move it aside; never edit it. |
| `cannot check out 8fb6017` (golden test) or `could not check out 8fb6017` (`--redo-arm`) | Shallow clone. Run `git fetch --unshallow`. |
| Dataset download attempts or a different dataset version | Run with `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` after fetching the cache once (2.3). |
| A test fails only on one machine | Check that the checkout equals GitHub's `main`: `git fetch origin && git status` and `git log --oneline origin/main..HEAD` (should print nothing). |
