"""Flower ServerApp for deployment (``flwr run``): the referee rounds over real SuperNodes.

The run is configured by ``[tool.flwr.app.config]`` in pyproject.toml, overridable with
``flwr run . <connection> --run-config "rounds=5 name='flower-referee'"`` (flwr only
accepts override keys that are declared there). Keys are the ``RunConfig`` field names
with ``-`` for ``_`` (``local-steps`` is a comma-separated string, ``""`` for the
default), plus ``timeout`` (seconds per round trip), ``wait-for-nodes`` (seconds to wait
for all SuperNodes), ``allow-reserved-seed`` and ``strict`` (abort on any device error).
A relative ``out-dir`` resolves against the working directory of ``flower-superlink``
(the ServerApp is its subprocess).

The ServerApp itself loads the data partition and an fp32 model only to write the
engine's test metrics (``metrics.jsonl``); it never trains or scores.
"""
from __future__ import annotations

import dataclasses
from logging import INFO
from pathlib import Path

import torch
from flwr.app import ArrayRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.supercore import log

from referee.config import RunConfig
from referee.engine import begin_run, build_server_eval, log_metrics
from referee.flower_app.payload import vec_to_array
from referee.flower_app.strategy import RefereeStrategy
from referee.model import get_b

# same rule as scripts/run.py: 0-9 main experiment, 100-104 pilot
RESERVED_SEEDS = set(range(0, 10)) | set(range(100, 105))
_EXTRA_KEYS = {"timeout", "wait-for-nodes", "allow-reserved-seed", "strict"}


def config_from_run_config(run_config: dict) -> RunConfig:
    """Flower run config (kebab-case keys) -> RunConfig; refuses reserved seeds."""
    fields = {f.name.replace("_", "-"): f for f in dataclasses.fields(RunConfig)}
    unknown = set(run_config) - set(fields) - _EXTRA_KEYS
    if unknown:
        raise ValueError(f"unknown run-config keys: {sorted(unknown)}")
    values = {}
    for key, f in fields.items():
        if key not in run_config:
            continue
        v = run_config[key]
        if f.name == "local_steps":
            v = [int(x) for x in str(v).split(",") if x.strip()] or None
        elif f.type in ("int", int):
            v = int(v)
        elif f.type in ("float", float):
            v = float(v)
        else:
            v = str(v)
        values[f.name] = v
    cfg = RunConfig(**values)
    if cfg.seed in RESERVED_SEEDS and not bool(run_config.get("allow-reserved-seed", False)):
        raise ValueError(f"seed {cfg.seed} is reserved (0-9 main, 100-104 pilot)")
    return cfg


app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    run_config = dict(context.run_config)
    cfg = config_from_run_config(run_config)
    rng, d = begin_run(cfg)
    log(INFO, "Writing config.json, metrics.jsonl, audit.jsonl, nodes.jsonl to %s",
        Path(d).resolve())
    model, test_batches, label_ids, hashes = build_server_eval(cfg)

    def on_round_end(r, b, seconds):
        log_metrics(d, r, model, b, test_batches, label_ids, seconds)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    strategy = RefereeStrategy(
        cfg, d, rng, on_round_end=on_round_end, expected_hashes=hashes,
        wait_for_nodes=float(run_config.get("wait-for-nodes", 600.0)),
        strict=bool(run_config.get("strict", False)))
    strategy.start(grid, ArrayRecord({"b": vec_to_array(get_b(model))}),
                   num_rounds=cfg.rounds, timeout=float(run_config.get("timeout", 3600.0)))
