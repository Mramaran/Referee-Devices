# Referee Devices (Phase 1)

Federated LoRA fine-tuning of `facebook/opt-125m` on AG News where inference-only devices
score the trainers' proposals and a mixing program protects the worst-off devices.
This repository holds the round engine, the Flower app and the pilot that decides whether
the project continues with referee mixing.

Details of every step: `docs/superpowers/plans/2026-11-21-referee-devices-phase1.md`
(the plan) and `docs/superpowers/specs/2026-11-21-referee-devices-v2-design.md` (the design).

## Requirements

* **Linux x86_64.** `requirements.lock.txt` pins Linux x86_64 wheels, including the CUDA 13
  build of torch 2.15.0 (`nvidia-*-cu13`, `cuda-toolkit 13.2`). On Windows use WSL.
* **GPU machines:** an NVIDIA driver that supports CUDA 13 (`nvidia-smi` shows
  `CUDA Version: 13.x` or newer). With an older driver `torch.cuda.is_available()` is
  False and the 4-bit/8-bit inference models refuse to build. Colab/Kaggle: check
  `nvidia-smi` first.
* **CPU-only laptops** (the Step 7 referee, `peak_mem.py`): the lock installs there too
  (the CUDA wheels are large but unused). To avoid them, install everything except torch
  and the CUDA packages from the lock, then the CPU build of the same torch version:

  ```bash
  grep -vE '^(torch|triton|nvidia-|cuda-)' requirements.lock.txt > /tmp/referee-cpu-lock.txt
  uv pip install --python .venv/bin/python -r /tmp/referee-cpu-lock.txt
  uv pip install --python .venv/bin/python torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
  ```

  Such a node runs its inference model in fp32 (`infer-quant="fp32"`); 4-bit and 8-bit
  need CUDA.
* **A full git clone** (not `--depth 1`): `scripts/pilot.py` looks for the freeze commit in
  the history and refuses a shallow clone. Fix one with `git fetch --unshallow`.

## Install

```bash
git clone <repo-url> && cd <repo>
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
uv pip install --python .venv/bin/python --no-deps -e ".[dev]"
```

Every machine that takes part in one comparison must install from the same commit and the
same lock: the Flower app checks each node's split hash and token fingerprint, and the
pilot summary refuses arms of a seed run with different data or (unless
`--allow-mixed-hardware`) different GPUs or library versions.

### Model and data cache

The real runs need `facebook/opt-125m` and AG News (`fancyzhx/ag_news`) in the Hugging Face
cache. Fetch them once with internet access, then work offline:

```bash
.venv/bin/python -c "from transformers import AutoTokenizer, AutoModelForCausalLM as M; \
AutoTokenizer.from_pretrained('facebook/opt-125m'); M.from_pretrained('facebook/opt-125m'); \
from referee.data import _hf_agnews; _hf_agnews()"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
```

The Flower nodes also cache their own tokenised rows under `~/.cache/referee/nodes`
(`$REFEREE_NODE_CACHE`).

## Tests

```bash
.venv/bin/python -m pytest -q
```

The tests use a tiny random OPT and synthetic data only (no download, no GPU).

## The user steps, in order

Seeds: 200-201 for development and tuning, 100-104 for the pilot only, 0-9 for the main
experiment only. The scripts refuse the wrong tier.

1. **Task 7, Steps 5-6 (GPU):** first real 5-node run and its noise floor:
   `python scripts/run.py --name mv5 --seed 200 --arm referee`, then
   `python scripts/plot_curves.py runs/mv5`; tune `lr`, `local_steps` or `rounds` on dev seeds
   only and record them as `RunConfig` defaults (then update `[tool.flwr.app.config]` in
   `pyproject.toml` and run `pytest tests/test_flower_parity.py`); rerun as `mv5b` and note
   the difference in `docs/midway/notes.md`.
2. **Task 8, Steps 5-6:** `python scripts/agreement_check.py --seed 200 --rounds 5` (writes
   `docs/midway/agreement_sb64.json`; if it says so, rerun with `--score-batch 128`, and if
   that fails too set `infer_quant='8bit'`); peak memory with `scripts/peak_mem.py` and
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
