"""Per-round trace (B, mixing weights, per-device test loss) of one arm on the tiny factory.

Uses only names that exist at commit 8fb6017, because tests/golden/record.py runs this file
inside a worktree checked out at that commit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from referee import engine
from referee.audit import AuditLog, read_audit
from referee.config import RunConfig
from referee.model import get_b

GOLDEN_ARMS = ("fedavg", "uniform", "referee", "referee_trainers_only", "superquantile",
               "superquantile_referee")


def trace(arm: str, out_dir, factory) -> dict:
    """Run 3 rounds of ``arm`` (the loop of ``engine.run``) and keep B after every round.

    Returns {"b": [flat B per round], "w": [logged weights per round],
             "test_loss": [per-device test losses at rounds 0..R]}.
    """
    torch.set_num_threads(1)
    cfg = RunConfig(name=f"golden_{arm}", seed=7, arm=arm, n_trainers=4, n_infer_only=4,
                    rounds=3, lr=1e-2, score_batch=64, infer_quant="fp32",
                    out_dir=str(out_dir))
    rng, d = engine.begin_run(cfg)
    devices, fp32_model, _source = engine._setup(cfg, factory)
    audit = AuditLog(Path(d) / "audit.jsonl")
    test_batches = engine._test_batches(devices, cfg, devices[0].pad_token_id)
    label_ids = devices[0].label_ids
    b = get_b(fp32_model)
    excess_state = engine.monitor_reference(devices, b, cfg)
    last_excess = np.full(len(devices), np.nan)
    last_monitor = np.full(len(devices), np.nan)

    test_loss = [engine._evaluate(fp32_model, b, test_batches, label_ids)[0]]
    bs = []
    for r in range(1, cfg.rounds + 1):
        b = engine.run_round(r, devices, b, excess_state, cfg, audit, rng,
                             last_excess, last_monitor)
        bs.append([float(x) for x in b.detach().cpu().double().flatten().tolist()])
        test_loss.append(engine._evaluate(fp32_model, b, test_batches, label_ids)[0])
    ws = [[float(x) for x in rec["w"]] for rec in read_audit(Path(d) / "audit.jsonl")]
    return {"b": bs, "w": ws, "test_loss": test_loss}
