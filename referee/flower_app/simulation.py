"""In-process Flower run: RefereeStrategy + ClientApp over a synchronous ``LocalGrid``.

``flwr.simulation.run_simulation`` needs Ray, which this project does not install, so
``LocalGrid`` implements the ``flwr.serverapp.Grid`` interface directly: each pushed
``Message`` gets an id and is handed to ``client_app(message, context_of_its_node)``
at once; ``pull_messages`` returns the replies. No threads, no network, deterministic.
"""
from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from flwr.app import ArrayRecord, Context, Message, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid
from flwr.supercore.task_identity import TaskIdentity

from referee.config import RunConfig
from referee.engine import _setup, _test_batches, begin_run, log_metrics
from referee.flower_app.client import make_client_app
from referee.flower_app.payload import NODE_IDX_KEY, vec_to_array
from referee.flower_app.strategy import RefereeStrategy
from referee.model import get_b


class LocalGrid(Grid):
    """Synchronous in-process Grid over ``{node_id: device idx}``.

    ``reply_order_seed`` (optional) shuffles the order replies come back in, to show the
    strategy does not depend on arrival order.
    """

    def __init__(self, client_app: ClientApp, node_ids: dict[int, int],
                 reply_order_seed: int | None = None):
        self.client_app = client_app
        self.contexts = {nid: Context(run_id=0, node_id=nid,
                                      node_config={NODE_IDX_KEY: idx},
                                      state=RecordDict(), run_config={})
                         for nid, idx in node_ids.items()}
        self._replies: dict[str, Message] = {}
        self._shuffle = (np.random.default_rng(reply_order_seed)
                         if reply_order_seed is not None else None)
        self._run = None

    def set_run(self, run) -> None:
        self._run = run

    @property
    def run(self):
        return self._run

    def create_message(self, content: RecordDict, message_type: str, dst_node_id: int,
                       group_id: str, ttl: float | None = None) -> Message:
        return Message(content, dst_node_id, message_type, ttl=ttl, group_id=group_id)

    def get_node_ids(self) -> Iterable[int]:
        return list(self.contexts)

    def push_messages(self, messages: Iterable[Message]) -> Iterable[str]:
        ids = []
        for msg in messages:
            msg.metadata.__dict__["_message_id"] = uuid.uuid4().hex
            reply = self.client_app(msg, self.contexts[msg.metadata.dst_node_id])
            reply.metadata.__dict__["_message_id"] = uuid.uuid4().hex
            self._replies[msg.metadata.message_id] = reply
            ids.append(msg.metadata.message_id)
        return ids

    def pull_messages(self, reply_to_message_ids: Iterable[str] | None = None, *,
                      message_ids: Iterable[str] | None = None) -> Iterable[Message]:
        wanted = reply_to_message_ids if reply_to_message_ids is not None else message_ids
        keys = list(self._replies) if wanted is None else [k for k in wanted if k in self._replies]
        if self._shuffle is not None:
            keys = [keys[i] for i in self._shuffle.permutation(len(keys))]
        return [self._replies.pop(k) for k in keys]

    def send_and_receive(self, messages: Iterable[Message], *,
                         timeout: float | None = None) -> Iterable[Message]:
        return self.pull_messages(list(self.push_messages(messages)))


@contextmanager
def _server_identity(run_id: int = 0, node_id: int = 1) -> Iterator[None]:
    """Set the identity a ServerApp process gets from the Flower runtime (Message needs
    ``TaskIdentity.run_id`` / ``node_id``); restore it afterwards."""
    saved = (TaskIdentity._task_id, TaskIdentity._run_id, TaskIdentity._node_id)
    TaskIdentity.task_id, TaskIdentity.run_id, TaskIdentity.node_id = 0, run_id, node_id
    try:
        yield
    finally:
        TaskIdentity._task_id, TaskIdentity._run_id, TaskIdentity._node_id = saved


def run_flower_simulation(cfg: RunConfig, base_factory=None,
                          reply_order_seed: int | None = None,
                          wrap_client: Callable[[ClientApp], Callable] | None = None,
                          strict: bool = False) -> Path:
    """``engine.run`` through Flower: same config.json, metrics.jsonl and audit.jsonl.

    Devices are built once (``engine._setup``) and each node's ClientApp context names
    its device idx; node ids deliberately do not follow device order. ``wrap_client``
    (tests) wraps the ClientApp, e.g. to inject failures.
    """
    rng, d = begin_run(cfg)
    devices, fp32_model, _source = _setup(cfg, base_factory)
    label_ids = devices[0].label_ids
    test_batches = _test_batches(devices, cfg, devices[0].pad_token_id)

    client_app = make_client_app(lambda _cfg, ctx: devices[int(ctx.node_config[NODE_IDX_KEY])])
    node_ids = {1000 + 7 * (cfg.n_devices - i): i for i in range(cfg.n_devices)}
    grid = LocalGrid(wrap_client(client_app) if wrap_client else client_app, node_ids,
                     reply_order_seed)

    def on_round_end(r, b, seconds):
        log_metrics(d, r, fp32_model, b, test_batches, label_ids, seconds)

    strategy = RefereeStrategy(cfg, d, rng, on_round_end=on_round_end,
                               expected_hashes=[dv.split_hash for dv in devices], strict=strict)
    with _server_identity():
        strategy.start(grid, ArrayRecord({"b": vec_to_array(get_b(fp32_model))}),
                       num_rounds=cfg.rounds)
    return d
