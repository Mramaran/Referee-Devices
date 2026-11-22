"""In-process Flower run: RefereeStrategy + ClientApp over a synchronous ``LocalGrid``.

``flwr.simulation.run_simulation`` needs Ray, which this project does not install, so
``LocalGrid`` implements the ``flwr.serverapp.Grid`` interface directly: each pushed
``Message`` gets an id and is handed to ``client_app(message, context_of_its_node)``
at once; ``pull_messages`` returns the replies. No threads, no network, deterministic.
"""
from __future__ import annotations

import time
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
from referee.engine import (_setup, _test_batches, begin_run, log_metrics, write_data_info,
                            write_run_summary)
from referee.flower_app.client import make_client_app
from referee.flower_app.payload import NODE_IDX_KEY, vec_to_array
from referee.flower_app.strategy import DEFAULT_TIMEOUT, RefereeStrategy
from referee.model import get_b


class LocalGrid(Grid):
    """Synchronous in-process Grid over ``{node_id: device idx}``.

    ``reply_order_seed`` (optional) shuffles the order replies come back in, to show the
    strategy does not depend on arrival order. ``drop_node`` takes a node offline (it
    leaves ``get_node_ids`` and never answers again, like a crashed SuperNode) and
    ``add_node`` connects a new one (like a restarted SuperNode with a fresh node id).
    Node ids in ``silent`` stay online but never answer (a hung node: replies time out).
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
        self.offline: set[int] = set()
        self.silent: set[int] = set()

    def drop_node(self, node_id: int) -> None:
        self.offline.add(node_id)

    def add_node(self, node_id: int, idx: int) -> None:
        self.offline.discard(node_id)
        self.contexts[node_id] = Context(run_id=0, node_id=node_id, node_config={NODE_IDX_KEY: idx},
                                         state=RecordDict(), run_config={})

    def set_run(self, run) -> None:
        self._run = run

    @property
    def run(self):
        return self._run

    def create_message(self, content: RecordDict, message_type: str, dst_node_id: int,
                       group_id: str, ttl: float | None = None) -> Message:
        return Message(content, dst_node_id, message_type, ttl=ttl, group_id=group_id)

    def get_node_ids(self) -> Iterable[int]:
        return [nid for nid in self.contexts if nid not in self.offline]

    def push_messages(self, messages: Iterable[Message]) -> Iterable[str]:
        ids = []
        for msg in messages:
            msg.metadata.__dict__["_message_id"] = uuid.uuid4().hex
            if msg.metadata.dst_node_id in self.offline | self.silent:   # never answered
                ids.append(msg.metadata.message_id)
                continue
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
                          strict: bool = False,
                          grid_events: dict[int, Callable[[LocalGrid], None]] | None = None,
                          timeout: float = DEFAULT_TIMEOUT) -> Path:
    """``engine.run`` through Flower: same config.json, data.json, metrics.jsonl and
    audit.jsonl (plus nodes.jsonl / nodes.json).

    Devices are built once (``engine._setup``) and each node's ClientApp context names
    its device idx; node ids (``node_ids_for``) deliberately do not follow device order.
    ``wrap_client`` (tests) wraps the ClientApp, e.g. to inject failures;
    ``grid_events[r](grid)`` (tests) runs after round ``r``, e.g. to drop or add a node.
    """
    t_start = time.perf_counter()
    rng, d = begin_run(cfg)
    devices, fp32_model, source = _setup(cfg, base_factory)
    hashes, fps = [dv.split_hash for dv in devices], [dv.token_fp() for dv in devices]
    write_data_info(d, hashes, fps, source)
    label_ids = devices[0].label_ids
    test_batches = _test_batches(devices, cfg, devices[0].pad_token_id)

    client_app = make_client_app(lambda _cfg, ctx: devices[int(ctx.node_config[NODE_IDX_KEY])])
    grid = LocalGrid(wrap_client(client_app) if wrap_client else client_app,
                     node_ids_for(cfg.n_devices), reply_order_seed)
    setup_seconds = time.perf_counter() - t_start

    def on_round_end(r, b, seconds):
        log_metrics(d, r, fp32_model, b, test_batches, label_ids, seconds)
        if grid_events and r in grid_events:
            grid_events[r](grid)

    strategy = RefereeStrategy(cfg, d, rng, on_round_end=on_round_end, expected_hashes=hashes,
                               expected_fps=fps, strict=strict)
    with _server_identity():
        strategy.start(grid, ArrayRecord({"b": vec_to_array(get_b(fp32_model))}),
                       num_rounds=cfg.rounds, timeout=timeout)
    write_run_summary(d, time.perf_counter() - t_start, setup_seconds, cfg.rounds)
    return d


def node_ids_for(n_devices: int) -> dict[int, int]:
    """``{node_id: device idx}`` of the simulation's nodes (ids not in device order)."""
    return {1000 + 7 * (n_devices - i): i for i in range(n_devices)}
