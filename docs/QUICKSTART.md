# Quickstart: set up and run on a GPU or CPU machine

Copy-paste steps, in order. Pick **one** path: GPU (A) or CPU (B). Run every command from
the repo folder. For details, reasons and more troubleshooting, see [`SETUP.md`](SETUP.md).

| You have | Use |
|---|---|
| Linux (or WSL) with an NVIDIA GPU, and `nvidia-smi` shows `CUDA Version: 13.x` or newer | **A. GPU** |
| No NVIDIA GPU, or `nvidia-smi` shows 12.x or lower, or the command is missing | **B. CPU** |

Windows: run `wsl --install -d Ubuntu` in an admin PowerShell first, then do everything
inside Ubuntu, with the repo in `~/` (not `/mnt/c/`). macOS is not supported.

---

## Step 1. Get the code and `uv` (both)

```bash
git clone https://github.com/Mramaran/perceptron-fl.git
```
```bash
cd perceptron-fl
```
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
```bash
source $HOME/.local/bin/env
```
```bash
uv venv --python 3.11 .venv
```

Use a full clone (not `--depth 1`). Already cloned? `cd` into it, `git pull`, and continue.
Reinstalling? Delete the old environment first with `rm -rf .venv`.

---

## Step 2. Install

### A. GPU

```bash
uv pip install --python .venv/bin/python -r requirements.lock.txt
```
```bash
uv pip install --python .venv/bin/python --no-deps -e ".[dev]"
```

Check. It should print `2.15.0+cu13x True <your GPU name>`:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

`False` means the driver is too old: update it, or `rm -rf .venv` and use path B.

### B. CPU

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

Check. It should print `2.15.0+cpu None`:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

---

## Step 3. Download the model and dataset once (both, needs internet)

```bash
.venv/bin/python -c "from transformers import AutoTokenizer, AutoModelForCausalLM as M; AutoTokenizer.from_pretrained('facebook/opt-125m'); M.from_pretrained('facebook/opt-125m'); from referee.data import _hf_agnews; _hf_agnews()"
```

About 250 MB for the model plus AG News, into `~/.cache/huggingface/`. After this, everything
runs offline.

---

## Step 4. Run the tests (both)

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pytest -q
```

Expected: about `412 passed, 1 skipped` in 2-3 minutes on either machine. The tests use a
tiny model on the CPU and need no GPU.

---

## Step 5. A live run

### A. GPU (about 2.5 minutes)

8 devices (4 trainers, 4 judge-only referees on a 4-bit model), method B, 3 rounds:

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name live --seed 200 --arm superquantile_referee --n-trainers 4 --n-infer-only 4 --rounds 3 --score-batch 256
```
```bash
.venv/bin/python scripts/plot_curves.py runs/live
```

Open `runs/live/curves.png`.

### B. CPU (slow: about 27 minutes for 1 round)

Same run with the GPU hidden and fp32 referees (4-bit needs CUDA):

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name live_cpu --seed 200 --arm superquantile_referee --n-trainers 4 --n-infer-only 4 --rounds 1 --score-batch 256 --infer-quant fp32
```
```bash
.venv/bin/python scripts/plot_curves.py runs/live_cpu
```

Open `runs/live_cpu/curves.png`. CPU numbers (fp32 referees) are not comparable with the
published 4-bit results: use this run to show the system working, not to quote results.

---

## Step 6. The demo dashboard (both)

For the finals day only (commands, keys, backup laptop), see [`FINALS_DEMO.md`](FINALS_DEMO.md).

Terminal 1:

```bash
.venv/bin/python scripts/dashboard.py
```

Open http://127.0.0.1:8765. To open it from another machine on the same network, add
`--host 0.0.0.0` and browse to `http://<this-machine-ip>:8765`.

Terminal 2, a run for the dashboard to follow live (**GPU**, about 40 seconds per round):

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name jury1 --seed 201 --arm superquantile_referee --n-trainers 4 --n-infer-only 4 --rounds 5 --score-batch 256
```

On **CPU**, skip the live run: copy a finished run folder made on a GPU machine (the whole
folder, for example `runs/jury1/`) into `runs/`, pick it under **Run**, and press **Replay**.

The page has three modes (buttons at the top):

- **Guided demo**: six beats for the projector (Setup, Judge, Mix, Converge, Dropout,
  Evidence). Space or → next, ← back, 1-6 jump, ↑/↓ step through the outage in beat 5, Esc to
  Explore. It opens the recorded `demo_drop` run (compared with `demo_drop_fedavg`) when both
  are in `runs/`. Link for the finals: http://127.0.0.1:8765/?mode=guided&story=bank
- **Explore**: one run round by round. **Follow live** jumps to each new round; **Compare
  with** draws a second run dashed; **Replay** and the left/right arrow keys step through
  rounds. A device that is offline in a round is greyed out, and its column reads "offline".
- **Evidence**: the 10-seed results, drawn from `docs/midway/*_summary.json` and
  `docs/pitch/deck_numbers.json` (the same files the slides use).

**Bank story** relabels every mode as one bank with eight branches (labels only, same numbers).

The two demo runs for the guided mode (**GPU**, about 10 minutes each; device 3 is offline in
rounds 6-9):

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name demo_drop --seed 201 --arm superquantile_referee --n-trainers 4 --n-infer-only 4 --rounds 15 --score-batch 256 --drop 3:6-9
```

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run.py --name demo_drop_fedavg --seed 201 --arm fedavg --n-trainers 4 --n-infer-only 4 --rounds 15 --score-batch 256 --drop 3:6-9
```

On a **CPU** laptop, copy the finished `runs/demo_drop/` and `runs/demo_drop_fedavg/`
folders from the GPU machine into `runs/`; the guided demo replays them.

---

## Rules for every run

- Use a new `--name` each time; an existing folder with other settings is refused.
- Use seed `200` or `201`. Seeds 0-9 and 100-104 are reserved for the reported experiments.
- Keep the `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` prefix so no machine downloads a
  different dataset version.
- All options: `.venv/bin/python scripts/run.py --help`.

## Common errors

| Error | Fix |
|---|---|
| `uv: command not found` | `source $HOME/.local/bin/env`, or open a new terminal. |
| `quant='4bit' requires CUDA (bitsandbytes)` | You are on CPU: add `--infer-quant fp32` and the `CUDA_VISIBLE_DEVICES=""` prefix. |
| `AttributeError: ... '_cuda_getCurrentRawStream'` in the tests | `bitsandbytes` is installed with CPU torch: `uv pip uninstall --python .venv/bin/python bitsandbytes`. |
| `seed ... is reserved` | Use seed 200 or 201. |
| CUDA out of memory | Close other GPU programs, or use `--score-batch 128`. |
| Dashboard: `Address already in use` | Another copy is running: stop it, or add `--port 8766`. |
| Dashboard: "No runs yet" | Start a run (Step 5), or copy a run folder into `runs/`. |
| `cannot check out 8fb6017` in a test | Shallow clone: `git fetch --unshallow`. |

More: [`SETUP.md`](SETUP.md) section 7, and [`RUNNING.md`](RUNNING.md) section 8.
