"""Does a 4-bit GPU referee rank proposals like an fp32 one?

``python scripts/agreement_check.py --seed 200 --rounds 5 [--score-batch 64]``

Four trainers produce proposals each round; the same validation batches are scored by an
fp32 GPU model, a 4-bit GPU model and an fp32 CPU model, and the three pairwise
agreements are written as JSON, by default to ``docs/midway/agreement_sb<N>.json`` (N =
score batch, so a rerun at 128 keeps the 64 result). That per-batch record is what
``scripts/pilot.py`` reads, so it is ALWAYS written; ``--out PATH`` only adds a copy at PATH.
Decision (plan Task 8 Step 5): pass
-> keep 4bit with score_batch >= N; fail at 64 -> rerun with --score-batch 128; fail at
>= 128 -> set infer_quant='8bit' in referee/config.py. ``scripts/pilot.py`` refuses a
frozen config that contradicts the recorded decisions. Seeds 0-9 and 100-104 are refused.
Needs CUDA.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from referee import seeds  # noqa: E402
from referee.score import ScoreRow  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RERUN_BATCH = 128


def agreement(rows_a: list[ScoreRow], rows_b: list[ScoreRow]) -> dict:
    """Compare two scorers on aligned rows (same proposals, same batch)."""
    if len(rows_a) != len(rows_b):
        raise ValueError("rows_a and rows_b must be aligned")
    corrs, diffs, gains_a, ses = [], [], [], []
    for a, b in zip(rows_a, rows_b):
        ga, gb = np.asarray(a.gains, dtype=np.float64), np.asarray(b.gains, dtype=np.float64)
        diffs.append(np.abs(ga - gb))
        gains_a.append(np.abs(ga))
        ses.append(np.asarray(a.se, dtype=np.float64))
        if len(ga) < 2 or np.ptp(ga) == 0 or np.ptp(gb) == 0:
            continue
        ra, rb = rankdata(ga), rankdata(gb)
        if np.array_equal(ra, rb):
            c = 1.0
        elif np.array_equal(ra, len(ra) + 1 - rb):
            c = -1.0
        else:
            c = float(np.clip(np.corrcoef(ra, rb)[0, 1], -1.0, 1.0))
        corrs.append(c)
    mean_diff = float(np.concatenate(diffs).mean()) if diffs else 0.0
    mean_gain = float(np.concatenate(gains_a).mean()) if gains_a else 0.0
    mean_se = float(np.concatenate(ses).mean()) if ses else float("nan")
    if mean_gain == 0:
        ratio = 0.0 if mean_diff == 0 else float("nan")
    else:
        ratio = mean_diff / mean_gain
    return {"spearman": float(np.mean(corrs)) if corrs else float("nan"),
            "mean_abs_diff": mean_diff, "mean_abs_gain": mean_gain,
            "mean_se": mean_se, "ratio": float(ratio)}


def decide(a: dict, score_batch: int) -> dict:
    """The plan's decision for an fp32-vs-4bit agreement measured at ``score_batch``."""
    ok = a["spearman"] >= 0.8 and a["ratio"] <= 0.5
    if ok:
        action = f"keep 4bit with score_batch >= {score_batch}"
    elif score_batch < RERUN_BATCH:
        action = f"rerun with --score-batch {RERUN_BATCH}"
    else:
        action = "set infer_quant='8bit' in referee/config.py"
    return {"rule": "fp32 vs 4bit: spearman >= 0.8 and ratio <= 0.5",
            "spearman": a["spearman"], "ratio": a["ratio"], "passed": bool(ok),
            "score_batch": int(score_batch), "action": action}


def default_out(score_batch: int) -> Path:
    return ROOT / "docs" / "midway" / f"agreement_sb{score_batch}.json"


def _require_4bit(model) -> None:
    """The reused inference-only model must really be 4-bit quantized."""
    if not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("the inference-only model is not 4-bit quantized; "
                           "build_devices must be called with infer_quant='4bit'")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--score-batch", type=int, default=64)
    p.add_argument("--n-batches", type=int, default=8)
    p.add_argument("--out", default=None,
                   help="extra copy of the output JSON; the per-batch record "
                        "docs/midway/agreement_sb<score-batch>.json, which pilot.py reads, "
                        "is always written as well")
    return p


def main(argv=None) -> dict:
    parser = _parser()
    args = parser.parse_args(argv)
    if seeds.is_reserved(args.seed):
        parser.error(f"seed {args.seed} {seeds.RESERVED_MSG}")
    import torch

    if not torch.cuda.is_available():
        parser.error("CUDA is required (fp32 and 4-bit GPU scorers)")

    from referee.config import RunConfig
    from referee.engine import _steps, build_devices, collate
    from referee.model import build_model, get_b
    from referee.propose import rescale_to_median, train_proposal
    from referee.score import score_proposals

    cfg = RunConfig(name="agreement", seed=args.seed, n_trainers=4, n_infer_only=1,
                    rounds=args.rounds, score_batch=args.score_batch)
    torch.manual_seed(cfg.seed)
    devices = build_devices(cfg)
    label_ids, pad_id = devices[0].label_ids, devices[0].pad_token_id
    _require_4bit(devices[cfg.n_trainers].model)
    scorers = {"fp32_gpu": devices[0].model,
               "4bit": devices[cfg.n_trainers].model,
               "cpu": build_model("fp32", "cpu", a_seed=cfg.seed)}
    rows = {k: [] for k in scorers}
    raw_rows = {k: [] for k in scorers}  # [round][batch] -> {base_loss, gains, se}
    secs = {k: 0.0 for k in scorers}
    n_pass = {k: 0 for k in scorers}

    rng = np.random.default_rng(cfg.seed)
    b_global = get_b(devices[0].model)
    for r in range(cfg.rounds):
        batches = []
        for _ in range(args.n_batches):
            d = devices[int(rng.integers(len(devices)))]
            idx = rng.choice(len(d.val), size=min(cfg.score_batch, len(d.val)), replace=False)
            batches.append(collate(d.val, idx, pad_id))
        raw = []
        for d in devices[:cfg.n_trainers]:
            steps = _steps(cfg, d.idx)
            tb = [collate(d.train, rng.choice(len(d.train), size=min(cfg.train_batch, len(d.train)),
                                              replace=False), pad_id) for _ in range(steps)]
            raw.append(train_proposal(d.model, b_global, tb, steps, cfg.lr, label_ids))
        scored = rescale_to_median(raw)
        for name, model in scorers.items():
            dev = next(model.parameters()).device
            raw_rows[name].append([])
            if r == 0:  # untimed warm-up pass
                wb = {k: v.to(dev) for k, v in batches[0].items()}
                score_proposals(model, b_global, scored, wb, label_ids, own_idx=None)
            for batch in batches:
                bt = {k: v.to(dev) for k, v in batch.items()}
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                rows[name].append(score_proposals(model, b_global, scored, bt, label_ids, own_idx=None))
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                secs[name] += time.perf_counter() - t0
                row = rows[name][-1]
                raw_rows[name][-1].append({"base_loss": float(row.base_loss),
                                           "gains": [float(x) for x in row.gains],
                                           "se": [float(x) for x in row.se]})
                n_pass[name] += 1
        b_global = b_global + torch.stack(scored).mean(0)
        print(f"round {r + 1}/{cfg.rounds} done", flush=True)

    pairs = {"fp32_gpu_vs_4bit": agreement(rows["fp32_gpu"], rows["4bit"]),
             "fp32_gpu_vs_cpu": agreement(rows["fp32_gpu"], rows["cpu"]),
             "4bit_vs_cpu": agreement(rows["4bit"], rows["cpu"])}
    result = {"seed": cfg.seed, "rounds": cfg.rounds, "score_batch": cfg.score_batch,
              "n_batches": args.n_batches, "pairs": pairs,
              "seconds_per_scoring_pass": {k: secs[k] / max(n_pass[k], 1) for k in secs},
              "rows": raw_rows,
              "decision": decide(pairs["fp32_gpu_vs_4bit"], cfg.score_batch)}
    for name, a in pairs.items():
        print(f"{name:18s} spearman={a['spearman']:.3f} ratio={a['ratio']:.3f} "
              f"mean_abs_diff={a['mean_abs_diff']:.5f} mean_abs_gain={a['mean_abs_gain']:.5f} "
              f"mean_se={a['mean_se']:.5f}")
    print("seconds/pass:", {k: round(v, 3) for k, v in result["seconds_per_scoring_pass"].items()})
    print("decision:", result["decision"]["action"])
    text = json.dumps(result, indent=2, allow_nan=True)
    record = default_out(cfg.score_batch)
    outs = [record]
    if args.out and Path(args.out).resolve() != record.resolve():
        outs.append(Path(args.out))
    for out in outs:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"wrote {out}" + (" (the per-batch record pilot.py reads)" if out == record else ""))
    return result


if __name__ == "__main__":
    main()
