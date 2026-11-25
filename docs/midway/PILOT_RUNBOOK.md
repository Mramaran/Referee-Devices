# Pilot runbook: from a fresh clone to `GATE: PASS/FAIL`

This runbook covers Task 10 of the plan: the agreement check, the stall check, the freeze
commit and the 5-seed pilot. The general install notes are in `README.md`; this file is the
exact sequence for the pilot, with the decisions already taken and the ones still open.

## Where things stand (25 Nov 2026)

- Tasks 1-9 are done. `python -m pytest -q` passes (228 tests).
- Learning rate is decided: **lr = 1e-4**, already in `referee/config.py` and in
  `[tool.flwr.app.config]` in `pyproject.toml`. See `docs/midway/notes.md` for the three dev runs.
- **Still open:** score_batch (64 in the code now; 128 or 256 expected) and whether the 4-bit
  referee passes the agreement check.
- **Not done yet:** agreement-check record, stall check, freeze commit, pilot. An agreement check
  at score_batch 128 was started and stopped by hand after round 1; it left no record, so
  start it again from scratch.

## Time and load (RTX 4060 Laptop 8 GB, 16 threads, 16 GB RAM)

| Step | Runs | Time | Main load |
|---|---|---|---|
| 3. Agreement check | 5 rounds | ~40 min (~9 min/round) | **CPU** (~7 threads; an fp32 model runs on CPU), ~3 GB RAM, GPU nearly idle |
| 4. Stall check at 128 | 4 | ~1 h 20 min (estimate) | **GPU** near 100% |
| 4. Stall check at 256 (if needed) | 4 | ~1 h 20 min (estimate) | **GPU** near 100% |
| 7. Pilot | 15 | ~5 h (estimate) | **GPU** near 100% |

The 8-node times are estimates from the 5-node runs (~12.5 min each); the first stall run gives
the real number. Total is about 7-8 hours back to back.

Before a long step: plug the laptop in, stop it from sleeping, close browsers and other heavy
apps (RAM was at 11 of 16 GB with swap in use), and leave the GPU to these runs.

## 1. Setup (once per machine)

```bash
git clone https://github.com/Mramaran/perceptron-fl.git
```

```bash
cd perceptron-fl
```

Use a full clone (no `--depth 1`); the pilot looks for the freeze commit in the history.

Check the driver supports CUDA 13 (`CUDA Version: 13.x` or newer in the header):

```bash
nvidia-smi
```

Create the environment and install the pinned packages (needs [uv](https://docs.astral.sh/uv/)):

```bash
uv venv --python 3.11 .venv
```

```bash
uv pip install --python .venv/bin/python -r requirements.lock.txt
```

```bash
uv pip install --python .venv/bin/python --no-deps -e ".[dev]"
```

Activate it in **every** shell you use below:

```bash
source .venv/bin/activate
```

Download the model and dataset once (needs internet):

```bash
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM as M; AutoTokenizer.from_pretrained('facebook/opt-125m'); M.from_pretrained('facebook/opt-125m'); from referee.data import _hf_agnews; _hf_agnews()"
```

Then work offline in every shell (avoids Hub rate limits and network stalls mid-run):

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
```

## 2. Check the install

```bash
python -m pytest -q
```

Expect `228 passed` in about a minute. Also confirm the GPU is visible:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Agreement check (~40 min, CPU-heavy)

Does the 4-bit GPU referee rank proposals like a full-precision one? Run it at 128, the
score_batch we expect to freeze at or above:

```bash
python scripts/agreement_check.py --seed 200 --rounds 5 --score-batch 128 2>&1 | tee runs/agreement_sb128.log
```

It writes `docs/midway/agreement_sb128.json`. Read the decision it prints:

- **Pass:** 4-bit is fine at score_batch >= 128. Go to step 4.
- **Fail at 128:** set `infer_quant: str = "8bit"` in `referee/config.py` and
  `infer-quant = "8bit"` in `pyproject.toml`, run `python -m pytest -q`, then go to step 4.
  8-bit scoring is slower, so the times above go up.

If you end up freezing 256 (step 4), the record at 128 also covers it: the pilot uses the
record with the largest score_batch not above the frozen one.

Commit the record:

```bash
git add docs/midway/agreement_sb128.json && git commit -m "docs: agreement check record at score_batch 128"
```

## 4. Stall check (~1 h 20 min per score_batch, GPU-heavy)

Dev seeds 200-201, arms referee and uniform, the same 8-node setup as the pilot. Start at 128:

```bash
python scripts/stall_check.py --score-batch 128 2>&1 | tee runs/stall_sb128.log
```

The last line reads `max referee no-update share: X -> <next step>`. Do what it says:

- If it says 128 is fine (share <= 0.30), go to step 5 with 128.
- If it says to double, run 256 and read its last line the same way. The ladder stops at 256.

```bash
python scripts/stall_check.py --score-batch 256 2>&1 | tee runs/stall_sb256.log
```

Runs that already finished are skipped, so a stopped stall check can be restarted with the
same command. Copy the final table into `docs/midway/notes.md`.

## 5. Set score_batch and commit

In `referee/config.py`, set `score_batch: int = <value from step 4>` (the larger of the stall
value and the agreement minimum). Set the same `score-batch` in `[tool.flwr.app.config]` in
`pyproject.toml`. Then:

```bash
python -m pytest -q
```

```bash
git add referee/config.py pyproject.toml docs/midway/notes.md && git commit -m "feat: set score_batch from stall and agreement checks"
```

## 6. Freeze commit (exactly once, after step 5)

```bash
git commit --allow-empty -m "chore: freeze config and win rule before pilot"
```

From here until the pilot is done, do **not** change anything under `referee/` (except
`referee/flower_app/`), `scripts/pilot.py`, `pyproject.toml` or `requirements.lock.txt`. The
pilot refuses to run otherwise. Notes still go to `docs/midway/notes.md`.

```bash
git push
```

## 7. Pilot (~5 h, GPU-heavy)

5 seeds (100-104) x 3 arms (`referee`, `uniform`, `referee_trainers_only`), 8 nodes each. It
prints the frozen config first; check lr = 0.0001 and the score_batch you chose.

**One machine:**

```bash
python scripts/pilot.py 2>&1 | tee runs/pilot.log
```

Finished runs are skipped, so if it is stopped, run the same command again. Never change the
config and rerun a seed; the script refuses that.

**Two machines (halves the wall time):** both must be on the same commit with the same lock.
On machine A:

```bash
python scripts/pilot.py --seeds 100,101 2>&1 | tee runs/pilot_a.log
```

On machine B:

```bash
python scripts/pilot.py --seeds 102,103,104 2>&1 | tee runs/pilot_b.log
```

Then copy B's `runs/pilot/*_s102`, `*_s103` and `*_s104` folders into A's `runs/pilot/`. If the
GPUs differ, add `--allow-mixed-hardware` to the summary command below.

## 8. Verdict

```bash
python scripts/pilot.py --summarize-only
```

It prints the per-seed worst-device loss table and `GATE: PASS` or `GATE: FAIL`, and writes
`runs/pilot/summary.json`. PASS means the referee beat both baselines on at least 4 of 5
seeds. `runs/` is git-ignored, so keep the result in the repo:

```bash
cp runs/pilot/summary.json docs/midway/pilot_summary.json
```

```bash
git add docs/midway/pilot_summary.json docs/midway/notes.md && git commit -m "docs: pilot summary and gate verdict" && git push
```

## 9. Midway report (due 1 Dec)

Write `docs/midway/report.md` (one page): the minimum viable result (dev runs in
`notes.md`), the pilot verdict, revised dates, and the weak-device proposal (design §5.2)
named as a stretch goal.

## If something goes wrong

| Symptom | Fix |
|---|---|
| `refusing to run: no commit with subject ...` | Step 6 not done, or the subject is not exact. |
| `refusing to run: these files changed between the freeze commit and HEAD` | Something guarded changed after the freeze. Revert it; never make a second freeze commit. |
| `refusing to run: uncommitted changes in referee/ ...` | Commit or discard those changes before the pilot. |
| `refusing to run: no agreement-check record at score_batch <= N` | Step 3 record missing, or made at a larger score_batch than the one frozen. |
| `this is a shallow clone` | `git fetch --unshallow` |
| `torch.cuda.is_available()` is False | Driver too old for CUDA 13; update the NVIDIA driver. |
| CUDA out of memory | Close other GPU apps (`nvidia-smi` lists them) and rerun; finished runs are kept. |
| Hugging Face download errors mid-run | Do the download in step 1, then `export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`. |
