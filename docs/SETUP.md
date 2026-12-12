# Setup on any machine (GPU or CPU-only)

This guide takes a fresh machine to a working install, with or without an NVIDIA GPU, and
shows what to run on each. For the experiments in depth, read `docs/RUNNING.md`.
For the short copy-paste version, use [`QUICKSTART.md`](QUICKSTART.md).

## 0. Which path is yours

| Your machine | Path | What it can do |
|---|---|---|
| Linux with an NVIDIA GPU (driver supports CUDA 13) | **A: GPU install** | everything: tests, results, figures, live runs with the 4-bit referees (the published setup), all experiments |
| Linux without an NVIDIA GPU, or a GPU with an older driver | **B: CPU install** | tests, results, figures, live runs with fp32 referees (slow), the CPU referee node in the Flower demo |
| Windows 10/11 | WSL first (section 1), then A or B inside Ubuntu | same as the Linux row that matches the GPU |
| macOS | not supported | the lock file pins Linux x86_64 wheels; use a Linux machine, WSL, or a Linux VM (CPU path) |

Check for a usable GPU:

```bash
nvidia-smi
```

Path A needs this command to work and to show `CUDA Version: 13.x` or newer in its header.
If the command is missing or shows 12.x or lower, either update the NVIDIA driver or take
path B.

Common to both paths:

- Python 3.11 (installed by `uv` below, so the system Python doesn't matter)
- `git`, `curl`, internet access for the first install
- Disk: about 6 GB for the GPU path, about 2 GB for the CPU path, plus about 1 GB for the
  model and dataset cache
- RAM: 8 GB minimum, 16 GB recommended for CPU runs

## 1. Windows only: WSL

In PowerShell as administrator:

```powershell
wsl --install -d Ubuntu
```

Reboot if asked, open **Ubuntu** from the Start menu, and create the Linux user. Do every
remaining step inside that Ubuntu shell. Keep the project in the Linux home folder (`~/`):
`/mnt/c/...` works but is much slower.

GPU users: install the normal NVIDIA **Windows** driver (not a Linux driver inside WSL).
`nvidia-smi` inside Ubuntu should then show the GPU.

Basic tools, if missing:

```bash
sudo apt update && sudo apt install -y git curl
```

## 2. Get the code and `uv`

```bash
git clone https://github.com/Mramaran/perceptron-fl.git
cd perceptron-fl
```

Use a full clone, not `--depth 1`; a golden test looks up an old commit. Repair a shallow
clone with `git fetch --unshallow`.

Install `uv` (the package manager the lock file is made for), then open a new shell or
load its path:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
source $HOME/.local/bin/env
```

Create the environment (this downloads Python 3.11 if needed):

```bash
uv venv --python 3.11 .venv
```

## 3A. GPU install

```bash
uv pip install --python .venv/bin/python -r requirements.lock.txt
```

```bash
uv pip install --python .venv/bin/python --no-deps -e ".[dev]"
```

Check it:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected: `2.15.0+cu13x True <your GPU name>`. If it prints `False`, the driver is too old
for CUDA 13: update it, or switch to path B in a fresh `.venv`.

## 3B. CPU-only install

Installing the lock unchanged would pull about 4 GB of CUDA libraries you can't use. Install
the CPU build of the same torch version, then the rest of the lock without the CUDA
packages and `bitsandbytes` (CUDA-only: importing it with CPU torch crashes the tests):

```bash
uv pip install --python .venv/bin/python --no-deps "$(grep -E '^torch==' requirements.lock.txt)" --index-url https://download.pytorch.org/whl/cpu
```

```bash
grep -vE '^(torch==|triton==|nvidia-|cuda-|bitsandbytes==)' requirements.lock.txt > .venv/requirements.cpu.txt
```

```bash
uv pip install --python .venv/bin/python --no-deps -r .venv/requirements.cpu.txt
```

```bash
uv pip install --python .venv/bin/python --no-deps -e ".[dev]"
```

Check it:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Expected: `2.15.0+cpu None`. This command should print `0` (no CUDA packages installed):

```bash
uv pip list --python .venv/bin/python | grep -c nvidia
```

## 4. Model and dataset cache (both paths, once, needs internet)

```bash
.venv/bin/python -c "from transformers import AutoTokenizer, AutoModelForCausalLM as M; AutoTokenizer.from_pretrained('facebook/opt-125m'); M.from_pretrained('facebook/opt-125m'); from referee.data import _hf_agnews; _hf_agnews()"
```

This downloads `facebook/opt-125m` (about 250 MB) and AG News into `~/.cache/huggingface/`.
From then on, run everything offline with `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`, so every
machine uses the same cached dataset version.

Optionally, activate the environment so `python`, `pytest` and `flwr` mean the project's
copies (the commands below use `.venv/bin/python` and work either way):

```bash
source .venv/bin/activate
```

## 5. Verify the install (both paths)

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pytest -q
```

Expected: about `412 passed, 1 skipped` in 2-3 minutes (the skipped one is a golden test that only runs
on the torch build and platform its fixture was recorded with). The tests use a tiny model on the CPU,
so the result is the same on both paths.

## 6. Run it

### 6.1 Rebuild the published results (both paths, seconds, no GPU used)

This needs the run folders, which git does not store (they are large). Get `runs/main/`
(50 folders) and `runs/extra/` (44 folders) from a teammate and put them under `runs/`,
keeping the folder names. Then:

```bash
.venv/bin/python scripts/main_experiment.py --summarize-only
```

```bash
.venv/bin/python scripts/extra_experiment.py --summarize-only
```

```bash
.venv/bin/python scripts/plot_main.py && .venv/bin/python scripts/plot_extra.py
```

The summaries print the tables and write `runs/main/summary.json` and
`runs/extra/summary.json`, which must equal `docs/midway/main_summary.json` and
`docs/midway/extra_summary.json`. Check with:

```bash
cmp runs/main/summary.json docs/midway/main_summary.json && cmp runs/extra/summary.json docs/midway/extra_summary.json && echo MATCH
```

The figures are rewritten into `docs/midway/figures/`, identical to the committed ones. Without
the run folders the summaries refuse and list what is missing; the committed tables and
figures in `docs/midway/` are still there to show.

### 6.2 A live run, GPU (about 2.5 minutes)

8 simulated devices (4 trainers, 4 inference-only referees on a 4-bit model), method B,
3 rounds, on a dev seed:

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name live --seed 200 --arm superquantile_referee --n-trainers 4 --n-infer-only 4 --rounds 3 --score-batch 256
```

```bash
.venv/bin/python scripts/plot_curves.py runs/live
```

Open `runs/live/curves.png`. Measured on an RTX 4060 Laptop GPU: 2 min 36 s; the worst
device's accuracy went from 45.7% to 77.9%.

### 6.3 A live run, CPU-only (slow)

Same run with two changes: hide any GPU, and use fp32 referees (4-bit needs CUDA). One
round is enough to show the pipeline:

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name live_cpu --seed 200 --arm superquantile_referee --n-trainers 4 --n-infer-only 4 --rounds 1 --score-batch 256 --infer-quant fp32
```

```bash
.venv/bin/python scripts/plot_curves.py runs/live_cpu
```

Measured on a 16-thread laptop CPU: 27 minutes for this 1-round run (2 min setup, about
4 min to evaluate the starting model, 13 min for the round, then a final evaluation;
partly slowed by a GPU run on the same machine). Each extra round adds about 15-20 minutes. That is too slow to do live in
front of an audience; on a CPU-only laptop, show a run recorded on a GPU machine instead
(section 6.4). A CPU run uses fp32 referees, so its numbers are not comparable with the
published 4-bit results; use it to show the system working, not to quote results.

### 6.4 The demo dashboard (both paths)

A local web page that shows a run as it happens: the 8 devices with their accuracy (the
worst-off one marked), the referee score table (how much each device says each trainer's
update helps or hurts it), the mixing weights the method chose, and the worst-device loss and
accuracy curves. It needs no internet and nothing beyond the project's install.

It has three modes, picked with the buttons at the top or `?mode=` in the link:

- **Guided demo** (`?mode=guided`): six beats for presenting (1 Setup, 2 Judge, 3 Mix,
  4 Converge, 5 Dropout, 6 Evidence). Keys: Space or → next, ← back, 1-6 jump, ↑/↓ step through
  the outage rounds in beat 5, Esc to Explore. When `runs/demo_drop` and `runs/demo_drop_fedavg`
  exist and the link names no run, it opens them. On a run with no outage, beat 5 says so.
- **Explore** (the default): one run round by round, with the controls below.
- **Evidence** (`?mode=evidence`): the 10-seed comparison drawn from
  `docs/midway/main_summary.json`, `docs/midway/extra_summary.json` and
  `docs/pitch/deck_numbers.json`, the files the pitch deck reads.

The guided demo's two runs take device 3 offline for rounds 6-9 (`--drop DEVICE:FIRST-LAST`,
devices numbered from 1 as on the page; simulation only). They take about 10 minutes each on the GPU:

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name demo_drop --seed 201 --arm superquantile_referee --n-trainers 4 --n-infer-only 4 --rounds 15 --score-batch 256 --drop 3:6-9
```

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name demo_drop_fedavg --seed 201 --arm fedavg --n-trainers 4 --n-infer-only 4 --rounds 15 --score-batch 256 --drop 3:6-9
```

Each folder has a `provenance.txt` with the commit and the command. A CPU laptop replays copies
of the two folders.

Terminal 1, the dashboard:

```bash
.venv/bin/python scripts/dashboard.py
```

Open http://127.0.0.1:8765 in a browser. To show it from another machine on the same network,
add `--host 0.0.0.0` and open `http://<this-machine-ip>:8765` there.

Terminal 2, a run for it to follow (GPU, about 40 seconds per round on an RTX 4060 laptop):

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name jury1 --seed 201 --arm superquantile_referee --n-trainers 4 --n-infer-only 4 --rounds 5 --score-batch 256
```

The page picks the newest run and, with **Follow live** on, jumps to each round as it is
written. Other controls:

- **Run**: any run folder under `runs/`, including the published `main/...` runs.
- **Compare with**: draws a second run dashed on the curves, for example a `fedavg` run of the
  same seed (`--arm fedavg --name jury1_fedavg`).
- **Replay** steps through a finished run from round 0; the slider and the left/right arrow
  keys move one round at a time.
- **Bank story** relabels the page as one bank with eight branches: Head office (the 60% site)
  and three regional hubs train; four town and rural branches only judge on a basic PC; the
  worst-off device becomes "served worst". It only changes labels and text. Every number is the
  same, and a banner states that AG News stands in for customer messages. Click it again for
  the plain device view.
- A device offline in a round (a `--drop` run) is greyed out, and in the score table its column reads
  "offline" with weight 0.
- A link can preselect runs, mode and story: `http://127.0.0.1:8765/?run=jury1&compare=jury1_fedavg&story=bank`,
  or for the finals `http://127.0.0.1:8765/?mode=guided&story=bank`.

On a CPU-only laptop, copy a run folder made on a GPU machine (for example `runs/jury1/`)
into `runs/` and replay it. Copy the whole folder; the dashboard only reads it.

### 6.5 Rules that apply to every live run

- Use a new `--name` each time; an existing folder with other settings is refused.
- Use seeds 200 or 201 for demos. Seeds 0-9 and 100-104 are reserved for the reported
  experiments and are refused.
- `--arm` can be `fedavg`, `uniform`, `referee`, `referee_trainers_only`, `superquantile`,
  `superquantile_referee` (method B), `vote_referee`, `fedmgda`, `fedprox` (needs `--mu`).
  `.venv/bin/python scripts/run.py --help` lists every option.
- Each run folder holds `config.json`, `data.json`, `metrics.jsonl` (per-device test loss and
  accuracy each round), `audit.jsonl` (each round's scores and mixing weights) and, after
  plotting, `curves.png`.

### 6.6 Full experiments and the Flower demo

- Full 30-round experiments (GPU, about 20-30 minutes per run): `docs/RUNNING.md`, section 6.
- Flower demo with 5 nodes on one machine, and a real CPU referee on a second laptop (works
  with the CPU install, `infer-quant="fp32"`): `scripts/flower_demo.md`.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `nvidia-smi: command not found` on a GPU machine | Install the NVIDIA driver (Windows driver for WSL). Or take path B. |
| `torch.cuda.is_available()` is `False` after path A | Driver older than CUDA 13: update it, or redo the install with path B in a fresh `.venv`. |
| `quant='4bit' requires CUDA (bitsandbytes)` | You are on CPU. Add `--infer-quant fp32` (and `CUDA_VISIBLE_DEVICES=""`). |
| `AttributeError: module 'torch._C' has no attribute '_cuda_getCurrentRawStream'` in the tests | `bitsandbytes` is installed next to CPU torch. Remove it: `uv pip uninstall --python .venv/bin/python bitsandbytes`. |
| CUDA out of memory | Close other GPU programs; or lower `--score-batch` to 128 (results then differ from the published setting). |
| The run tries to download, or the dataset version differs | Run section 4 once with internet, then keep the `HF_*_OFFLINE=1` prefix. |
| `cannot check out 8fb6017` in the golden test | Shallow clone: `git fetch --unshallow`. |
| `seed ... is reserved` | Use seed 200 or 201 for demos. |
| `refusing to run: uncommitted changes ...` | A file that decides results was edited. `git status`, then commit it on a branch or `git checkout -- <file>`. |
| `uv: command not found` right after installing it | `source $HOME/.local/bin/env`, or open a new shell. |
| Dashboard: `Address already in use` | Another copy is running, or the port is taken: stop it, or add `--port 8766`. |
| Dashboard shows "No runs yet" | It reads `<repo>/runs`; start a run (6.2), or pass `--runs-dir <folder>`. |
| Everything is very slow on WSL | Move the checkout from `/mnt/c/...` to `~/`. |

More messages and fixes: `docs/RUNNING.md`, section 8.
