"""Flower ClientApp: one federated device (trainer or inference-only referee).

Handlers (see ``payload`` for the wire format):

* ``@app.train()``  = Propose. A trainer runs ``train_proposal`` from the received global
  B on the row indices the server drew; an inference-only device replies with an empty
  update and ``num-examples = 0``.
* ``@app.evaluate()`` = Score. Every device scores the median-rescaled proposals on its
  validation batch with ``score_proposals`` and replies with the ScoreRow (plus its
  monitor-batch loss at the global B).
* ``@app.query("hello")`` reports which device this node is, its split sizes, the
  fingerprints of its rows (``split-hash``: positions and labels; ``token-fp``: the
  tokenised val/test ids), its effective quantisation and torch device, and its
  monitor-batch loss at the b_0 it is sent (the device's excess reference).
* ``@app.query("realised")`` reports the scoring batch's loss at the mixed B (verify
  step) and, when asked (last round), the monitor-batch loss at the mixed B.

Which device a node is comes from ``context.node_config["device-idx"]`` (SuperNode flag
``--node-config "device-idx=4"``); ``node_config["infer-quant"]`` optionally overrides the
inference-only model's quantisation on that node (e.g. ``"fp32"`` on a CPU-only laptop).

Every reply carries timing and memory of the node's ClientApp process:
``device-setup-seconds`` (building the Device: data + model), ``compute-seconds`` (the
step itself), ``process-seconds`` (wall time from the start of this process to the reply,
i.e. Python start-up, imports, FAB loading, device setup and the step; meaningful in
deployment, where Flower 1.44 starts one process per message), ``peak-rss-mb`` (this
process's peak resident memory) and, when the process used CUDA,
``cuda-max-allocated-mb`` / ``cuda-max-reserved-mb``.
"""
from __future__ import annotations

import json
import resource
import sys
import time
from typing import Callable

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, RecordDict
from flwr.clientapp import ClientApp

from referee.config import RunConfig
from referee.engine import (Device, build_node_device, device_loss_at, device_monitor_loss,
                            device_propose, device_score)
from referee.flower_app.payload import (NODE_IDX_KEY, NODE_QUANT_KEY, array_to_vec, metrics,
                                        record_cfg, record_vectors, score_row_record,
                                        vec_to_array)

DeviceProvider = Callable[[RunConfig, Context], Device]


def peak_rss_mb() -> float:
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb / (1024.0 * 1024.0) if sys.platform == "darwin" else kb / 1024.0


def process_seconds() -> float:
    """Wall seconds since this process started (-1 if unknown)."""
    try:
        import psutil

        return time.time() - psutil.Process().create_time()
    except Exception:  # psutil missing or unsupported platform
        return -1.0


def cuda_peaks_mb() -> dict:
    """This process's peak CUDA memory (allocated, reserved) in MB, if it used CUDA."""
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return {}
    mb = 1024.0 * 1024.0
    return {"cuda-max-allocated-mb": torch.cuda.max_memory_allocated() / mb,
            "cuda-max-reserved-mb": torch.cuda.max_memory_reserved() / mb}


def _stats(setup: float, compute: float) -> dict:
    return {"device-setup-seconds": setup, "compute-seconds": compute,
            "process-seconds": process_seconds(), "peak-rss-mb": peak_rss_mb(), **cuda_peaks_mb()}


def make_client_app(get_device: DeviceProvider) -> ClientApp:
    """A ClientApp whose node's ``Device`` comes from ``get_device(cfg, context)``."""
    app = ClientApp()

    def _device(msg: Message, context: Context) -> tuple[RunConfig, Device, float]:
        cfg = record_cfg(msg.content)
        t0 = time.perf_counter()
        d = get_device(cfg, context)
        return cfg, d, time.perf_counter() - t0

    @app.query("hello")
    def hello(msg: Message, context: Context) -> Message:
        cfg, d, setup = _device(msg, context)
        t0 = time.perf_counter()
        b0 = array_to_vec(msg.content["global"]["b"])
        monitor = device_monitor_loss(d, b0, cfg)
        compute = time.perf_counter() - t0
        node = ConfigRecord({"device-idx": int(d.idx), "is-trainer": bool(d.is_trainer),
                             "n-val": int(len(d.val)),
                             "n-train": int(len(d.train)) if d.is_trainer else 0,
                             "split-hash": str(d.split_hash or ""),
                             "token-fp": d.token_fp(),
                             "quant": str(d.quant), "torch-device": d.torch_device(),
                             "monitor-loss": float(monitor)})
        return Message(RecordDict({"node": node, "metrics": metrics(**_stats(setup, compute))}),
                       reply_to=msg)

    @app.train()
    def train(msg: Message, context: Context) -> Message:
        cfg, d, setup = _device(msg, context)
        if not d.is_trainer:  # inference-only: no update
            return Message(RecordDict({"update": ArrayRecord(),
                                       "metrics": metrics(**{"num-examples": 0},
                                                          **_stats(setup, 0.0))}),
                           reply_to=msg)
        t0 = time.perf_counter()
        b = array_to_vec(msg.content["global"]["b"])
        train_idx = list(msg.content["draw"]["train-idx"].numpy())
        delta = device_propose(d, b, train_idx, cfg)
        compute = time.perf_counter() - t0
        return Message(RecordDict({"update": ArrayRecord({"delta": vec_to_array(delta)}),
                                   "metrics": metrics(**{"num-examples": d.n_train},
                                                      **_stats(setup, compute))}),
                       reply_to=msg)

    @app.evaluate()
    def score(msg: Message, context: Context) -> Message:
        cfg, d, setup = _device(msg, context)
        t0 = time.perf_counter()
        b = array_to_vec(msg.content["global"]["b"])
        scored = record_vectors(msg.content["proposals"])
        own = int(msg.content["own"]["own-idx"])
        val_idx = msg.content["draw"]["val-idx"].numpy()
        row = device_score(d, b, scored, val_idx, own if own >= 0 else None, cfg)
        compute = time.perf_counter() - t0
        return Message(RecordDict({"score": score_row_record(row),
                                   "metrics": metrics(**_stats(setup, compute))}),
                       reply_to=msg)

    @app.query("realised")
    def realised(msg: Message, context: Context) -> Message:
        cfg, d, setup = _device(msg, context)
        t0 = time.perf_counter()
        b_new = array_to_vec(msg.content["global"]["b"])
        loss = device_loss_at(d, b_new, msg.content["draw"]["val-idx"].numpy())
        extra = {}
        if int(msg.content["realised"]["monitor"]):
            extra["monitor-loss"] = float(device_monitor_loss(d, b_new, cfg))
        compute = time.perf_counter() - t0
        return Message(RecordDict({"metrics": metrics(loss=float(loss), **extra,
                                                      **_stats(setup, compute))}),
                       reply_to=msg)

    return app


# ---- deployment: one SuperNode per device, device built from its own node_config ----

_NODE_CACHE: dict[tuple, Device] = {}


def node_device(cfg: RunConfig, context: Context) -> Device:
    """The device named by ``context.node_config``, built with ``build_node_device``.

    Flower 1.44 runs every message in a fresh ``flwr-clientapp`` process, so in
    deployment ``_NODE_CACHE`` never outlives one message: each message loads the model
    again and reads this device's tokenised rows from the on-disk node cache
    (``data.node_datasets``; built by the first message, normally ``query.hello``). The
    in-memory cache only helps when several messages share a process.
    """
    if NODE_IDX_KEY not in context.node_config:
        raise ValueError(f"SuperNode has no {NODE_IDX_KEY!r} in its node_config; start it "
                         f"with --node-config \"{NODE_IDX_KEY}=<0..{cfg.n_devices - 1}>\"")
    idx = int(context.node_config[NODE_IDX_KEY])
    quant = context.node_config.get(NODE_QUANT_KEY) or None
    key = (json.dumps(cfg.__dict__, sort_keys=True), idx, quant)
    if key not in _NODE_CACHE:
        _NODE_CACHE.clear()
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        _NODE_CACHE[key] = build_node_device(cfg, idx, None, None if quant is None else str(quant))
    return _NODE_CACHE[key]


app = make_client_app(node_device)
