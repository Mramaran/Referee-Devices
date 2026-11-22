"""RefereeStrategy: the engine's round as a Flower (1.44 Message API) Strategy.

Per round: ``configure_train`` / ``aggregate_train`` = Propose, ``configure_evaluate`` /
``aggregate_evaluate`` = Score + Mix (calls ``aggregate`` through ``engine.server_mix``,
writes the audit record, updates global B), then a ``query.realised`` round trip for the
verify step (and, in the last round, the realised gain), then the test metrics line.
Excess and realised gain come from each device's fixed monitor batch
(``engine.monitor_idx``); its reference, the monitor loss at b_0, is reported at hello.
``audit.jsonl`` and ``metrics.jsonl`` have the engine's exact format.

Determinism and parity with ``engine.run``: the strategy owns the round RNG
(``default_rng(cfg.seed)``) and draws every row index with ``engine.draw_round`` from the
split sizes the nodes report at ``query.hello``, in the engine's order; the indices travel
in the messages. Replies are always re-ordered by device idx (Flower returns them in
arrival order), so proposals, ScoreRows and the mix are identical to the engine's.

Absent devices (error reply, a node that went offline, no reply within ``timeout``, or a
malformed payload) are absent for that round: a missing proposal is left out, a missing
ScoreRow is filled by the plan's rule (worst present score, last excess, 0 if it never
reported; see ``engine.server_mix``), and the reason is written to the audit note. With
``strict=True`` any such event aborts the run instead.

Round trips go through ``flwr.serverapp.strategy.strategy_utils.send_and_receive``: a
destination that is no longer in ``grid.get_node_ids()`` (crashed, stopped or asleep
SuperNode, once the SuperLink notices) becomes a NODE_UNAVAILABLE error reply at once
instead of a wait of ``timeout`` seconds; messages carry ``ttl = timeout`` so stale
instructions expire. A restarted SuperNode registers with a new node id: before every
round, any unknown node id is sent hello (with b_0) and, if its split hash, token
fingerprint, role, sizes, effective quant and torch device match and the device's
previous node is offline, it takes that device over from this round on (noted in the
audit). A node whose hello fails, is malformed, mismatches or claims a device whose node
is still online is refused once with a note and never helloed again; only a node that
did not answer is retried.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from logging import INFO, WARNING
from pathlib import Path

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.common.constant import ErrorCode
from flwr.serverapp import Grid
from flwr.serverapp.strategy import Result, Strategy
from flwr.serverapp.strategy.strategy_utils import send_and_receive
from flwr.supercore import log

from referee.audit import AuditLog
from referee.config import RunConfig
from referee.engine import (draw_round, finish_realised, own_index, screen_proposal, server_mix,
                            set_reference, verify_gain)
from referee.flower_app.payload import (HELLO, REALISED, SCORE, TRAIN, array_to_vec,
                                        cfg_record, index_record, record_score_row,
                                        vec_to_array, vectors_record)
from referee.propose import rescale_to_median
from referee.score import ScoreRow

# called as on_round_end(round, b, seconds) after round 0 and every round
RoundEnd = Callable[[int, torch.Tensor, float], None]

DEFAULT_TIMEOUT = 600.0  # seconds per round trip


class RefereeStrategy(Strategy):
    """Referee Devices round logic over a Flower ``Grid``.

    ``start`` is overridden: the base ``Strategy.start`` runs train -> evaluate per round
    and only lets ``aggregate_train`` replace the global arrays, while a referee round
    needs (1) a node handshake before round 1 (device idx and split sizes, for the
    server-side draws), (2) the global B to change in ``aggregate_evaluate`` (mixing
    needs every device's scores), and (3) a third round trip after mixing (realised
    gain). The override keeps the base loop's shape and calls the four standard hooks.

    ``expected_hashes[i]`` / ``expected_fps[i]`` (optional) are the server's split hash and
    token fingerprint of device i's rows; a node reporting a different one at the first
    hello aborts the run (different data, tokenizer or code); a rejoining node is refused.
    """

    def __init__(self, cfg: RunConfig, run_dir: Path, rng: np.random.Generator,
                 on_round_end: RoundEnd | None = None, timeout: float = DEFAULT_TIMEOUT,
                 wait_for_nodes: float = 600.0, expected_hashes: list[str] | None = None,
                 strict: bool = False, expected_fps: list[str] | None = None):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.rng = rng
        self.on_round_end = on_round_end
        self.timeout = timeout
        self.wait_for_nodes = wait_for_nodes
        self.expected_hashes = expected_hashes
        self.expected_fps = expected_fps
        self.strict = strict
        self.nodes: dict[int, dict] = {}      # device idx -> what its node reported at hello
        self._rejected: set[int] = set()      # node ids refused for good (data mismatch)
        self._pending_notes: list[str] = []
        self.audit = AuditLog(self.run_dir / "audit.jsonl")
        self.excess_state = np.full(cfg.n_devices, np.nan)
        self.last_excess = np.full(cfg.n_devices, np.nan)
        self.last_monitor = np.full(cfg.n_devices, np.nan)
        self.b0: torch.Tensor | None = None
        self.num_rounds = cfg.rounds
        self.node_of: dict[int, int] = {}      # device idx -> Flower node id
        self.idx_of: dict[int, int] = {}       # Flower node id -> device idx
        self.n_val: list[int] = []
        self.n_train: list[int | None] = []
        self.b: torch.Tensor | None = None
        self._round: dict = {}

    # ---- helpers ----

    def _content(self, **records) -> RecordDict:
        return RecordDict({"cfg": cfg_record(self.cfg), **records})

    def _msg(self, idx: int, message_type: str, server_round: int, content: RecordDict) -> Message:
        return self._msg_to(self.node_of[idx], message_type, server_round, content)

    def _msg_to(self, node_id: int, message_type: str, server_round: int,
                content: RecordDict) -> Message:
        return Message(content, node_id, message_type, ttl=self.timeout, group_id=str(server_round))

    def _send(self, grid: Grid, messages: Iterable[Message]) -> list[Message]:
        """Send and collect replies; offline destinations become NODE_UNAVAILABLE errors."""
        return list(send_and_receive(grid, list(messages), self.timeout))

    def _problem(self, notes: list[str], text: str) -> None:
        """Record a device problem; abort in strict mode."""
        log(WARNING, text)
        if self.strict:
            raise RuntimeError(f"strict mode: {text}")
        notes.append(text)

    def _by_idx(self, replies: Iterable[Message], phase: str, server_round: int,
                expected: Iterable[int], notes: list[str]) -> dict[int, Message]:
        """Good replies keyed by device idx; errors, strangers and missing replies are
        recorded as problems."""
        out: dict[int, Message] = {}
        failed: set[int] = set()
        for rep in replies:
            idx = self.idx_of.get(rep.metadata.src_node_id)
            if idx is None:
                log(WARNING, "%s round %s: reply from unknown node %s", phase, server_round,
                    rep.metadata.src_node_id)
            elif rep.has_error():
                failed.add(idx)
                self._problem(notes, f"{phase}: device {idx} failed ({rep.error.reason})")
            else:
                out[idx] = rep
        for idx in expected:
            if idx not in out and idx not in failed:
                self._problem(notes, f"{phase}: no reply from device {idx}")
        return out

    def _node_stats(self, server_round: int, phase: str, replies: dict[int, Message]) -> None:
        with open(self.run_dir / "nodes.jsonl", "a") as f:
            for idx in sorted(replies):
                m = replies[idx].content.get("metrics", MetricRecord())
                rec = {"round": server_round, "phase": phase, "device": idx,
                       "node_id": int(replies[idx].metadata.src_node_id),
                       "device_setup_seconds": m.get("device-setup-seconds"),
                       "compute_seconds": m.get("compute-seconds"),
                       "process_seconds": m.get("process-seconds"),
                       "peak_rss_mb": m.get("peak-rss-mb"),
                       "cuda_max_allocated_mb": m.get("cuda-max-allocated-mb"),
                       "cuda_max_reserved_mb": m.get("cuda-max-reserved-mb")}
                if phase == "hello" and idx in self.nodes:
                    rec.update(quant=self.nodes[idx]["quant"],
                               torch_device=self.nodes[idx]["torch_device"])
                f.write(json.dumps(rec) + "\n")

    def _write_nodes(self) -> None:
        """nodes.json: per device, the node serving it and what it reported at hello."""
        (self.run_dir / "nodes.json").write_text(json.dumps(
            {str(i): self.nodes[i] for i in sorted(self.nodes)}, indent=2))

    # ---- handshake ----

    def _hello_content(self) -> RecordDict:
        """Hello carries b_0: the node replies with its monitor loss there (its reference)."""
        return self._content(**{"global": ArrayRecord({"b": vec_to_array(self.b0)})})

    @staticmethod
    def _parse_hello(rep: Message) -> dict:
        node = rep.content["node"]
        trainer = bool(node["is-trainer"])
        return {"idx": int(node["device-idx"]), "is_trainer": trainer,
                "n_val": int(node["n-val"]), "n_train": int(node["n-train"]) if trainer else None,
                "split_hash": str(node["split-hash"]), "token_fp": str(node["token-fp"]),
                "monitor": float(node["monitor-loss"]), "quant": str(node["quant"]),
                "torch_device": str(node["torch-device"])}

    def _mismatch(self, h: dict) -> str | None:
        """Why the node behind hello reply ``h`` cannot serve its device, or None."""
        idx = h["idx"]
        if not 0 <= idx < self.cfg.n_devices:
            return f"device idx {idx} out of range"
        if h["is_trainer"] != (idx < self.cfg.n_trainers):
            return f"device {idx} has the wrong role"
        if self.expected_hashes is not None and h["split_hash"] != self.expected_hashes[idx]:
            return (f"device {idx} holds different data rows than the server expects (split "
                    f"hash {h['split_hash']} != {self.expected_hashes[idx]}): every machine "
                    "needs the same code (requirements.lock.txt), the same AG News and the "
                    "same run config")
        if self.expected_fps is not None and h["token_fp"] != self.expected_fps[idx]:
            return (f"device {idx} tokenises its rows differently from the server (token "
                    f"fingerprint {h['token_fp']} != {self.expected_fps[idx]}): same "
                    "tokenizer, transformers version and code needed")
        if self.n_val and (h["n_val"], h["n_train"]) != (self.n_val[idx], self.n_train[idx]):
            return f"device {idx} reports different split sizes"
        return None

    def _register(self, h: dict, node_id: int, server_round: int) -> None:
        idx = h["idx"]
        old = self.node_of.get(idx)
        if old is not None:
            self.idx_of.pop(old, None)
        self.node_of[idx] = node_id
        self.idx_of[node_id] = idx
        set_reference(self.excess_state, idx, h["monitor"])
        self.nodes[idx] = {"node_id": int(node_id), "joined_round": int(server_round),
                           **{k: h[k] for k in ("quant", "torch_device", "split_hash", "token_fp")}}

    def connect(self, grid: Grid) -> None:
        """Wait for ``n_devices`` nodes and learn which device each one is."""
        n = self.cfg.n_devices
        deadline = time.monotonic() + self.wait_for_nodes
        while True:
            node_ids = sorted(grid.get_node_ids())
            if len(node_ids) >= n or time.monotonic() > deadline:
                break
            log(INFO, "Waiting for nodes: %s/%s connected", len(node_ids), n)
            time.sleep(2.0)
        if len(node_ids) < n:
            raise RuntimeError(f"only {len(node_ids)} of {n} nodes connected")
        hello = [self._msg_to(nid, HELLO, 0, self._hello_content()) for nid in node_ids]
        replies = self._send(grid, hello)
        sizes: dict[int, tuple[int, int | None]] = {}
        for rep in replies:
            if rep.has_error():
                raise RuntimeError(f"node {rep.metadata.src_node_id} failed hello: "
                                   f"{rep.error.reason}")
            h = self._parse_hello(rep)
            idx = h["idx"]
            if idx in self.node_of:
                raise RuntimeError(f"two nodes claim device {idx}")
            reason = self._mismatch(h)
            if reason:
                raise RuntimeError(reason)
            self._register(h, rep.metadata.src_node_id, 0)
            sizes[idx] = (h["n_val"], h["n_train"])
        if sorted(sizes) != list(range(n)):
            raise RuntimeError(f"devices {sorted(set(range(n)) - set(sizes))} did not answer")
        self.n_val = [sizes[i][0] for i in range(n)]
        self.n_train = [sizes[i][1] for i in range(n)]
        self._node_stats(0, "hello", {self.idx_of[r.metadata.src_node_id]: r for r in replies})
        self._write_nodes()

    def admit_new_nodes(self, grid: Grid, server_round: int) -> list[str]:
        """Hello every unknown node id (e.g. a restarted SuperNode) and let it take over its
        device if it matches and the device's previous node is offline. Returns notes.

        One attempt per node: a node whose hello reply is an error (its ClientApp failed),
        is malformed, does not match its device (data, role, sizes, or the effective quant
        and torch device the device ran with so far) or claims a device whose node is
        still online goes into the rejected set with a note and is not helloed again. Only
        a node that did not answer (no reply within ``timeout``, or it went offline:
        NODE_UNAVAILABLE) is tried again before the next round."""
        notes: list[str] = []
        online = set(grid.get_node_ids())
        new = sorted(online - set(self.idx_of) - self._rejected)
        if not new:
            return notes
        replies = self._send(grid, [self._msg_to(nid, HELLO, server_round, self._hello_content())
                                    for nid in new])
        joined: dict[int, Message] = {}
        answered: set[int] = set()

        def reject(nid: int, text: str) -> None:
            self._rejected.add(nid)
            self._problem(notes, text + "; not asked again")

        for rep in replies:
            nid = rep.metadata.src_node_id
            answered.add(nid)
            if rep.has_error():
                if rep.error.code == ErrorCode.NODE_UNAVAILABLE:
                    self._problem(notes, f"hello: new node {nid} went offline "
                                         f"({rep.error.reason}); will retry if it returns")
                else:
                    reject(nid, f"hello: new node {nid} failed ({rep.error.reason})")
                continue
            try:
                h = self._parse_hello(rep)
            except (KeyError, ValueError, TypeError) as ex:
                reject(nid, f"hello: malformed reply from new node {nid} ({ex!r})")
                continue
            reason = self._mismatch(h) or self._setup_mismatch(h)
            if reason:
                reject(nid, f"hello: node {nid} refused: {reason}")
                continue
            old = self.node_of.get(h["idx"])
            if old is not None and old in online:
                reject(nid, f"hello: node {nid} claims device {h['idx']}, which node {old} "
                            "still serves; ignored")
                continue
            self._register(h, nid, server_round)
            joined[h["idx"]] = rep
            notes.append(f"device {h['idx']} rejoined as node {nid}")
            log(INFO, "device %s rejoined as node %s", h["idx"], nid)
        for nid in new:
            if nid not in answered:
                self._problem(notes, f"hello: new node {nid} did not answer within "
                                     f"{self.timeout:g} s; will retry before the next round")
        if joined:
            self._node_stats(server_round, "hello", joined)
            self._write_nodes()
        return notes

    def _setup_mismatch(self, h: dict) -> str | None:
        """A rejoining node must run its device as before: same effective quant and torch
        device (cuda/cpu), so the device's scores stay comparable across the run."""
        prev = self.nodes.get(h["idx"])
        if prev is None:
            return None
        for key in ("quant", "torch_device"):
            if h[key] != prev[key]:
                return (f"device {h['idx']} ran with {key}={prev[key]!r} but the rejoining node "
                        f"reports {key}={h[key]!r}; restart it on the same hardware and config")
        return None

    # ---- Propose ----

    def configure_train(self, server_round: int, arrays: ArrayRecord, config: ConfigRecord,
                        grid: Grid) -> Iterable[Message]:
        val_idx, train_idx = draw_round(self.rng, self.cfg, self.n_val, self.n_train)
        notes, self._pending_notes = self._pending_notes, []
        self._round = {"val_idx": val_idx, "b": array_to_vec(arrays["b"]), "notes": notes}
        msgs = []
        for idx in sorted(train_idx):
            draws = (np.stack(train_idx[idx]) if train_idx[idx]
                     else np.zeros((0, 0), dtype=np.int64))
            msgs.append(self._msg(idx, TRAIN, server_round, self._content(
                **{"global": ArrayRecord({"b": vec_to_array(self._round["b"])}),
                   "draw": index_record(**{"train-idx": draws}), "train": config})))
        return msgs

    def aggregate_train(self, server_round: int, replies: Iterable[Message]
                        ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        notes = self._round["notes"]
        good = self._by_idx(replies, "train", server_round, range(self.cfg.n_trainers), notes)
        self._node_stats(server_round, "train", good)
        raw, owner, n_examples = [], [], []
        shape = self._round["b"].shape
        for idx in range(self.cfg.n_trainers):
            if idx not in good:
                continue
            try:
                update = good[idx].content["update"]
                if "delta" not in update:
                    self._problem(notes, f"train: empty update from device {idx}")
                    continue
                delta = array_to_vec(update["delta"])
                n_ex = int(good[idx].content["metrics"]["num-examples"])
            except (KeyError, ValueError, TypeError) as ex:
                self._problem(notes, f"train: malformed reply from device {idx} ({ex!r})")
                continue
            if not screen_proposal(idx, delta, notes, shape=shape):
                if self.strict:
                    raise RuntimeError(f"strict mode: {notes[-1]}")
                continue
            raw.append(delta)
            owner.append(idx)
            n_examples.append(n_ex)
        self._round.update(raw=raw, owner=owner, n_examples=n_examples)
        return None, MetricRecord({"proposals": len(raw)})

    # ---- Score + Mix ----

    def configure_evaluate(self, server_round: int, arrays: ArrayRecord, config: ConfigRecord,
                           grid: Grid) -> Iterable[Message]:
        raw, owner = self._round["raw"], self._round["owner"]
        scored = rescale_to_median(raw) if raw else []
        proposals = vectors_record(scored)
        b = ArrayRecord({"b": vec_to_array(self._round["b"])})
        msgs = []
        for idx in range(self.cfg.n_devices):
            own = own_index(owner, idx)
            msgs.append(self._msg(idx, SCORE, server_round, self._content(
                **{"global": b, "proposals": proposals,
                   "own": ConfigRecord({"own-idx": -1 if own is None else own}),
                   "draw": index_record(**{"val-idx": self._round["val_idx"][idx]}),
                   "evaluate": config})))
        return msgs

    def _row(self, idx: int, rep: Message, k: int, notes: list[str]) -> ScoreRow | None:
        try:
            row = record_score_row(rep.content["score"])
        except (KeyError, ValueError, TypeError, IndexError, AttributeError) as ex:
            self._problem(notes, f"score: malformed reply from device {idx} ({ex!r})")
            return None
        if row.gains.shape != (k,) or row.se.shape != (k,):
            self._problem(notes, f"score: device {idx} sent gains of shape {row.gains.shape} "
                                 f"and se of shape {row.se.shape}, expected ({k},)")
            return None
        return row

    def aggregate_evaluate(self, server_round: int, replies: Iterable[Message]
                           ) -> MetricRecord | None:
        r = self._round
        notes = r["notes"]
        good = self._by_idx(replies, "score", server_round, range(self.cfg.n_devices), notes)
        self._node_stats(server_round, "score", good)
        k = len(r["raw"])
        rows: list[ScoreRow | None] = [self._row(i, good[i], k, notes) if i in good else None
                                       for i in range(self.cfg.n_devices)]
        b_new = server_mix(server_round, rows, r["raw"], r["owner"], r["n_examples"],
                           self.excess_state, self.cfg, self.audit, r["b"], notes,
                           last_excess=self.last_excess, last_monitor=self.last_monitor)
        r["rows"] = rows
        self.b = b_new
        return MetricRecord({"scored": sum(row is not None for row in rows)})

    # ---- realised gain ----

    def _last_round(self, server_round: int) -> bool:
        return server_round == self.num_rounds

    def configure_realised(self, server_round: int) -> list[Message]:
        b = ArrayRecord({"b": vec_to_array(self.b)})
        flag = ConfigRecord({"monitor": int(self._last_round(server_round))})
        return [self._msg(idx, REALISED, server_round, self._content(
                    **{"global": b, "realised": flag,
                       "draw": index_record(**{"val-idx": self._round["val_idx"][idx]})}))
                for idx in range(self.cfg.n_devices)]

    def aggregate_realised(self, server_round: int, replies: Iterable[Message]) -> None:
        """Verify step for every round; in the last round also its realised gain."""
        notes: list[str] = []
        good = self._by_idx(replies, "realised", server_round, range(self.cfg.n_devices), notes)
        self._node_stats(server_round, "realised", good)
        n = self.cfg.n_devices
        verify, after = np.full(n, np.nan), np.full(n, np.nan)
        last = self._last_round(server_round)
        for idx, row in enumerate(self._round["rows"]):
            if idx not in good:
                continue
            try:
                m = good[idx].content["metrics"]
                verify[idx] = verify_gain(row, float(m["loss"]))
                if last:
                    after[idx] = float(m["monitor-loss"])
            except (KeyError, ValueError, TypeError) as ex:
                self._problem(notes, f"realised: malformed reply from device {idx} ({ex!r})")
        self.audit.set_verify(server_round, verify)
        if last:
            finish_realised(server_round, self.last_monitor, after, self.audit)
        if notes:
            self.audit.set_fields(server_round, realised_note="; ".join(notes))

    def summary(self) -> None:
        log(INFO, "RefereeStrategy: arm=%s, %s trainers + %s inference-only, %s rounds, "
            "seed %s, strict %s, run dir %s", self.cfg.arm, self.cfg.n_trainers,
            self.cfg.n_infer_only, self.cfg.rounds, self.cfg.seed, self.strict, self.run_dir)

    # ---- control loop ----

    def start(self, grid: Grid, initial_arrays: ArrayRecord, num_rounds: int = 3,
              timeout: float = DEFAULT_TIMEOUT, train_config: ConfigRecord | None = None,
              evaluate_config: ConfigRecord | None = None, evaluate_fn=None,
              should_stop=None) -> Result:
        """Handshake, then per round: Propose, Score + Mix, realised gain, metrics.

        Test metrics go through ``on_round_end`` (same numbers as the engine's);
        ``evaluate_fn`` and ``should_stop`` are not supported and raise.
        """
        if evaluate_fn is not None or should_stop is not None:
            raise ValueError("RefereeStrategy.start does not support evaluate_fn or "
                             "should_stop; pass on_round_end to the constructor instead")
        self.timeout = timeout
        self.summary()
        train_config = ConfigRecord() if train_config is None else train_config
        evaluate_config = ConfigRecord() if evaluate_config is None else evaluate_config
        self.b = array_to_vec(initial_arrays["b"])
        self.b0 = self.b.clone()
        self.num_rounds = num_rounds
        result = Result(arrays=initial_arrays)
        self.connect(grid)
        if self.on_round_end:
            self.on_round_end(0, self.b, 0.0)
        for rnd in range(1, num_rounds + 1):
            log(INFO, "[ROUND %s/%s]", rnd, num_rounds)
            t0 = time.perf_counter()
            self._pending_notes = self.admit_new_nodes(grid, rnd)
            arrays = ArrayRecord({"b": vec_to_array(self.b)})
            replies = self._send(grid, self.configure_train(rnd, arrays, train_config, grid))
            _, train_metrics = self.aggregate_train(rnd, replies)
            result.train_metrics_clientapp[rnd] = train_metrics
            replies = self._send(grid, self.configure_evaluate(rnd, arrays, evaluate_config, grid))
            result.evaluate_metrics_clientapp[rnd] = self.aggregate_evaluate(rnd, replies)
            self.aggregate_realised(rnd, self._send(grid, self.configure_realised(rnd)))
            seconds = time.perf_counter() - t0
            result.arrays = ArrayRecord({"b": vec_to_array(self.b)})
            # seconds covers the protocol round only, not the test evaluation (as engine)
            if self.on_round_end:
                self.on_round_end(rnd, self.b, seconds)
        return result
