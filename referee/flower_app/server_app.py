"""Flower ServerApp for deployment (``flwr run``): the referee rounds over real SuperNodes.

The run is configured by ``[tool.flwr.app.config]`` in pyproject.toml, overridable with
``flwr run . <connection> --run-config "rounds=5 name='flower-referee'"`` (flwr only
accepts override keys that are declared there). Keys are the ``RunConfig`` field names
with ``-`` for ``_`` (``local-steps`` is a comma-separated string, ``""`` for the
default), plus ``timeout`` (seconds per round trip, default 600; also the messages' TTL),
``wait-for-nodes`` (seconds to wait for all SuperNodes), ``allow-reserved-seed`` and
``strict`` (abort on any device error); the last two take true/false only.
A relative ``out-dir`` resolves against the working directory of ``flower-superlink``
(the ServerApp is its subprocess).

The ServerApp itself loads the data partition and an fp32 model only to write the
engine's test metrics (``metrics.jsonl``); it never trains or scores.
"""
from __future__ import annotations

import dataclasses
import time
from logging import INFO
from pathlib import Path

import torch
from flwr.app import ArrayRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.supercore import log

from referee import seeds
from referee.config import RunConfig
from referee.engine import (begin_run, build_server_eval, log_metrics, write_data_info,
                            write_run_summary)
from referee.flower_app.payload import vec_to_array
from referee.flower_app.strategy import DEFAULT_TIMEOUT, RefereeStrategy
from referee.model import get_b

_EXTRA_KEYS = {"timeout", "wait-for-nodes", "allow-reserved-seed", "strict"}


def parse_bool(value, key: str) -> bool:
    """A real bool, or the strings "true"/"false" (any case); anything else raises."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise ValueError(f"run-config {key} must be true or false, got {value!r}")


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
    cfg = RunConfig.from_dict(values)
    if cfg.scales != (1.0,):
        raise ValueError("step-scales other than '1' is not supported by the Flower app yet; "
                         "use scripts/run.py, scripts/stall_check.py or scripts/pilot.py")
    allow = parse_bool(run_config.get("allow-reserved-seed", False), "allow-reserved-seed")
    if seeds.is_reserved(cfg.seed) and not allow:
        raise ValueError(f"seed {cfg.seed} {seeds.RESERVED_MSG}")
    return cfg


app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    t_start = time.perf_counter()
    run_config = dict(context.run_config)
    cfg = config_from_run_config(run_config)
    strict = parse_bool(run_config.get("strict", False), "strict")
    rng, d = begin_run(cfg)
    log(INFO, "Writing config.json, data.json, metrics.jsonl, audit.jsonl, nodes.jsonl, "
        "nodes.json to %s", Path(d).resolve())
    ev = build_server_eval(cfg)
    write_data_info(d, ev.split_hashes, ev.token_fps, ev.source)
    setup_seconds = time.perf_counter() - t_start

    def on_round_end(r, b, seconds):
        log_metrics(d, r, ev.model, b, ev.test_batches, ev.label_ids, seconds)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    strategy = RefereeStrategy(
        cfg, d, rng, on_round_end=on_round_end, expected_hashes=ev.split_hashes,
        expected_fps=ev.token_fps,
        wait_for_nodes=float(run_config.get("wait-for-nodes", 600.0)), strict=strict)
    strategy.start(grid, ArrayRecord({"b": vec_to_array(get_b(ev.model))}),
                   num_rounds=cfg.rounds,
                   timeout=float(run_config.get("timeout", DEFAULT_TIMEOUT)))
    write_run_summary(d, time.perf_counter() - t_start, setup_seconds, cfg.rounds)
