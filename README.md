# Referee Devices (Phase 1)

Federated LoRA fine-tuning of `facebook/opt-125m` on AG News where inference-only devices
score the trainers' proposals and a mixing program protects the worst-off devices.
This repository holds the round engine, the Flower app and the pilot that decides whether
the project continues with referee mixing.

**Just want to set it up and run it?** Follow [`docs/QUICKSTART.md`](docs/QUICKSTART.md):
copy-paste steps for a GPU or a CPU-only machine, from clone to a live run and the dashboard.

Details of every step: `docs/superpowers/plans/2026-11-21-referee-devices-phase1.md`
(the plan) and `docs/superpowers/specs/2026-11-21-referee-devices-v2-design.md` (the design).

## Requirements

* **Linux x86_64.** `requirements.lock.txt` pins Linux x86_64 wheels, including the CUDA 13
  build of torch 2.15.0 (`nvidia-*-cu13`, `cuda-toolkit 13.2`). On Windows use WSL.
* **GPU machines:** an NVIDIA driver that supports CUDA 13 (`nvidia-smi` shows
  `CUDA Version: 13.x` or newer). With an older driver `torch.cuda.is_available()` is
  False and the 4-bit/8-bit inference models refuse to build. Colab/Kaggle: check
  `nvidia-smi` first.
* **CPU-only laptops** (the Step 7 referee, `peak_mem.py`): do NOT install the lock as
  is (it pulls the CUDA build of torch plus triton and the `nvidia-*`/`cuda-*` wheels, about
  4 GB installed). Use the CPU install
  below instead. Such a node runs its inference model in fp32 (`infer-quant="fp32"`);
  4-bit and 8-bit need CUDA.
* **A full git clone** (not `--depth 1`): `scripts/pilot.py` looks for the freeze commit in
  the history and refuses a shallow clone. Fix one with `git fetch --unshallow`.

## Install

GPU machines (and any machine that should match the lock exactly):

```bash
git clone <repo-url> && cd <repo>
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
uv pip install --python .venv/bin/python --no-deps -e ".[dev]"
```

CPU-only laptops: the CPU build of the locked torch version first, then the rest of the
lock without torch, triton, `nvidia-*`, `cuda-*` and `bitsandbytes` (CUDA-only; importing it
with CPU torch crashes the tests; the filtered copy goes into the
git-ignored `.venv/`), all with `--no-deps` so nothing pulls the CUDA wheels back in (the
lock is a complete dependency set, so nothing is missing):

```bash
git clone <repo-url> && cd <repo>
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --no-deps "$(grep -E '^torch==' requirements.lock.txt)" \
    --index-url https://download.pytorch.org/whl/cpu
grep -vE '^(torch==|triton==|nvidia-|cuda-|bitsandbytes==)' requirements.lock.txt > .venv/requirements.cpu.txt
uv pip install --python .venv/bin/python --no-deps -r .venv/requirements.cpu.txt
uv pip install --python .venv/bin/python --no-deps -e ".[dev]"
# checks: expect 0 and None
uv pip list --python .venv/bin/python | grep -c nvidia
.venv/bin/python -c "import torch; print(torch.version.cuda)"
```

After installing, activate the environment in every shell you use for the steps below
(`python`, `pytest` and `flwr` then mean the project's copies):

```bash
source .venv/bin/activate
```

Every machine that takes part in one comparison must install from the same commit and the
same lock: the Flower app checks each node's split hash and token fingerprint, and the
pilot summary refuses arms of a seed run with different data or (unless
`--allow-mixed-hardware`) different GPUs or library versions.

### Model and data cache

The real runs need `facebook/opt-125m` and AG News (`fancyzhx/ag_news`) in the Hugging Face
cache. Fetch them once with internet access (with `.venv` activated), then work offline:

```bash
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM as M; \
AutoTokenizer.from_pretrained('facebook/opt-125m'); M.from_pretrained('facebook/opt-125m'); \
from referee.data import _hf_agnews; _hf_agnews()"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
```

The Flower nodes also cache their own tokenised rows under `~/.cache/referee/nodes`
(`$REFEREE_NODE_CACHE`).

## Tests

```bash
python -m pytest -q          # with .venv activated (or .venv/bin/python -m pytest -q)
```

The tests use a tiny random OPT and synthetic data only (no download, no GPU).

## The user steps, in order

**Next up (pilot):** follow `docs/midway/PILOT_RUNBOOK.md`. It has the full setup, the
decisions taken so far (lr = 1e-4), and the remaining steps with times and expected load.

Run every command below from the repository root with the environment activated
(`source .venv/bin/activate`); `python` and `flwr` then refer to `.venv/bin/python` and
`.venv/bin/flwr`. Seeds: 200-201 for development and tuning, 100-104 for the pilot only,
0-9 for the main experiment only. The scripts refuse the wrong tier.

1. **Task 7, Steps 5-6 (GPU):** first real 5-node run and its noise floor:
   `python scripts/run.py --name mv5 --seed 200 --arm referee`, then
   `python scripts/plot_curves.py runs/mv5`; tune `lr`, `local_steps` or `rounds` on dev seeds
   only and record them as `RunConfig` defaults (then update `[tool.flwr.app.config]` in
   `pyproject.toml` and run `pytest tests/test_flower_parity.py`); rerun as `mv5b` and note
   the difference in `docs/midway/notes.md`.
2. **Task 8, Steps 5-6:** `python scripts/agreement_check.py --seed 200 --rounds 5` (always
   writes the per-batch record `docs/midway/agreement_sb64.json`, which `scripts/pilot.py`
   reads; `--out PATH` only adds a copy, so the plan's `--out docs/midway/agreement.json`
   is harmless; if it says so, rerun with `--score-batch 128`, and if that fails too set
   `infer_quant='8bit'`). The pilot accepts 4bit at the frozen score_batch only if the
   record with the largest score_batch not above it passed; peak memory with `scripts/peak_mem.py` and
   `scripts/memcap_probe.sh`. Commit the agreement JSON files.
3. **Task 9, Steps 6-7:** Flower demo on one machine, then the real CPU referee on a second
   laptop: runbook `scripts/flower_demo.md`. Record the numbers in `docs/midway/notes.md`.
4. **Stall check:** `python scripts/stall_check.py` (dev seeds 200-201, 8 nodes); follow its
   last line (double `--score-batch` along 64 -> 128 -> 256, or stop when it says the lever
   is exhausted).
5. **Set score_batch** in `referee/config.py` to max(stall-check value, agreement-check
   minimum) and commit.
6. **Freeze commit:** `git commit --allow-empty -m "chore: freeze config and win rule before pilot"`
   (exactly one such commit). After it, nothing under `referee/` (except
   `referee/flower_app/`), `scripts/pilot.py`, `pyproject.toml` or `requirements.lock.txt`
   may change until the pilot is done; notes go to `docs/midway/notes.md`.
7. **Pilot, split by seed:** all three arms of a seed on one machine, e.g.
   `python scripts/pilot.py --seeds 100,101` on one and `--seeds 102,103,104` on another.
8. **Copy the run directories** (`runs/pilot/<arm>_s<seed>/`) onto one machine.
9. **Verdict:** `python scripts/pilot.py --summarize-only` prints the table and
   `GATE: PASS` or `GATE: FAIL` and writes `runs/pilot/summary.json`.

## Bake-off: superquantile fallback (after the failed pilot gate)

The pilot gate failed, so the pre-declared fallback is superquantile aggregation, built as two
arms: `superquantile` (A, weights from the trainers' own loss) and `superquantile_referee`
(B, the referee program forced to apply a full step). `scripts/bakeoff.py` runs A, B and
`uniform` on dev seeds 200-201 with the pilot's settings (8 nodes, 30 rounds, lr 1e-4,
score_batch 256, 4-bit referees) and picks B only if its worst-device loss is strictly lower
than A's on both seeds, otherwise A. It refuses any other seed, skips finished runs on a
restart and writes `runs/bakeoff/summary.json`:

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/bakeoff.py 2>&1 | tee -a runs/bakeoff.log
```

Six runs of about 20 minutes each on an RTX 4060 laptop GPU. Result: `docs/midway/notes.md`.

## Main experiment (seeds 0-9)

`scripts/main_experiment.py` runs the five declared arms (`superquantile_referee`,
`uniform`, `fedavg`, `referee_trainers_only`, `superquantile`) with the pilot's settings on
main seeds 0-9. Split by seed across machines (all arms of a seed on one machine), every
machine on the same commit:

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/main_experiment.py --seeds 0,1,2,3,4 2>&1 | tee -a runs/main_s0-4.log
```

Rerun the same command after an interruption; finished runs are skipped. When all 50 run
folders (`runs/main/<arm>_s<seed>/`) are on one machine:
`python scripts/main_experiment.py --summarize-only`. The rule is in `docs/midway/notes.md`.
