"""Wire format of the Flower app: what each message carries, as Flower records.

Every message carries the run's ``RunConfig`` as JSON (``cfg/cfg-json``) so a node builds
the same data split as the server expects. Vectors travel as NumPy arrays inside
``ArrayRecord`` (serialised with ``np.save``, so the round trip is bit-exact): ``B`` and
proposal deltas as float32, a ``ScoreRow`` as three float64 arrays, sampled row indices
as int64. Scalars travel in ``ConfigRecord`` / ``MetricRecord``.

Message types (``flwr.app.MessageType`` categories plus an action):

``query.hello``     server -> every node; carries b_0; reply: the node's device idx, split
                    sizes, fingerprints and its monitor-batch loss at b_0 (its excess
                    reference).
``train``           Propose. server -> trainers; reply: ``update/delta`` (empty for an
                    inference-only device) and ``metrics/num-examples``.
``evaluate``        Score. server -> every device; carries global B, the median-rescaled
                    proposals and the device's own proposal index; reply: the ScoreRow,
                    including the monitor-batch loss at the global B (excess input).
``query.realised``  server -> every device after mixing; carries the new B; reply: the
                    scoring batch's loss at the new B (verify = base - this) and, in the
                    last round, the monitor-batch loss at the new B (realised gain).
"""
from __future__ import annotations

import json

import numpy as np
import torch
from flwr.app import Array, ArrayRecord, ConfigRecord, MetricRecord, RecordDict

from referee.config import RunConfig
from referee.score import ScoreRow

HELLO = "query.hello"
TRAIN = "train"
SCORE = "evaluate"
REALISED = "query.realised"

NODE_IDX_KEY = "device-idx"      # node_config key: which device this SuperNode is
NODE_QUANT_KEY = "infer-quant"   # optional node_config key: this node's inference quant


# ---- vectors ----

def vec_to_array(v) -> Array:
    """float32 torch/NumPy vector -> Array (exact)."""
    if isinstance(v, torch.Tensor):
        v = v.detach().float().cpu().numpy()
    return Array(np.ascontiguousarray(np.asarray(v, dtype=np.float32)))


def array_to_vec(a: Array) -> torch.Tensor:
    return torch.from_numpy(np.array(a.numpy(), dtype=np.float32, copy=True))


def vectors_record(vs) -> ArrayRecord:
    """Ordered list of vectors -> ArrayRecord with keys p0, p1, ..."""
    return ArrayRecord({f"p{i}": vec_to_array(v) for i, v in enumerate(vs)})


def record_vectors(rec: ArrayRecord) -> list[torch.Tensor]:
    return [array_to_vec(rec[f"p{i}"]) for i in range(len(rec))]


def index_record(**arrays) -> ArrayRecord:
    return ArrayRecord({k: Array(np.ascontiguousarray(np.asarray(v, dtype=np.int64)))
                        for k, v in arrays.items()})


# ---- ScoreRow ----

def score_row_record(row: ScoreRow) -> ArrayRecord:
    return ArrayRecord({
        "base-loss": Array(np.array([row.base_loss], dtype=np.float64)),
        "gains": Array(np.ascontiguousarray(np.asarray(row.gains, dtype=np.float64))),
        "se": Array(np.ascontiguousarray(np.asarray(row.se, dtype=np.float64))),
        "monitor-loss": Array(np.array([row.monitor_loss], dtype=np.float64)),
    })


def record_score_row(rec: ArrayRecord) -> ScoreRow:
    """ScoreRow from its record; a missing ``monitor-loss`` reads as NaN."""
    monitor = float(rec["monitor-loss"].numpy()[0]) if "monitor-loss" in rec else float("nan")
    return ScoreRow(base_loss=float(rec["base-loss"].numpy()[0]),
                    gains=np.array(rec["gains"].numpy(), dtype=np.float64),
                    se=np.array(rec["se"].numpy(), dtype=np.float64),
                    monitor_loss=monitor)


# ---- run config ----

def cfg_record(cfg: RunConfig) -> ConfigRecord:
    return ConfigRecord({"cfg-json": json.dumps(cfg.__dict__, sort_keys=True)})


def record_cfg(content: RecordDict) -> RunConfig:
    return RunConfig.from_dict(json.loads(content["cfg"]["cfg-json"]))


def metrics(**values) -> MetricRecord:
    return MetricRecord({k: (float(v) if isinstance(v, float) else int(v))
                         for k, v in values.items()})
