"""Absent devices, malformed replies, node data cache and run hygiene (Task 9 review fixes)."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from flwr.app import Array, ArrayRecord, Error, Message

from referee.audit import AuditLog, read_audit, recompute_w
from referee.config import RunConfig
from referee.engine import run, server_mix, verify_gain
from referee.flower_app import run_flower_simulation
from referee.flower_app.payload import score_row_record
from referee.flower_app.strategy import RefereeStrategy
from referee.mix import solve_mix
from referee.score import ScoreRow


def _rows(rng, n, k):
    return [ScoreRow(base_loss=float(1.0 + rng.random()), gains=rng.normal(0.05, 0.05, k),
                     se=rng.uniform(0.001, 0.01, k), monitor_loss=float(1.0 + rng.random()))
            for _ in range(n)]


def _mix_rounds(tmp_path, absent_round, n=5, k=2, rounds=(1, 2, 3)):
    cfg = RunConfig(name="x", seed=0)
    rng = np.random.default_rng(0)
    raw = [torch.randn(10), torch.randn(10)]
    audit = AuditLog(tmp_path / "audit.jsonl")
    excess_state = np.ones(n)          # references: monitor loss at b_0
    last_excess, last_monitor = np.full(n, np.nan), np.full(n, np.nan)
    b = torch.zeros(10)
    for r in rounds:
        rows = _rows(rng, n, k)
        if r == absent_round:
            rows[3] = None
        b = server_mix(r, rows, raw, [0, 1], [100, 50], excess_state, cfg, audit, b,
                       last_excess=last_excess, last_monitor=last_monitor)
        audit.set_verify(r, [verify_gain(row, 0.5) for row in rows])
    return cfg, read_audit(tmp_path / "audit.jsonl")


def _check_replay(rec, cfg):
    gains = np.array([[np.nan] * 2 if g is None else g for g in rec["gains"]], dtype=float)
    se = np.array([[np.nan] * 2 if s is None else s for s in rec["se"]], dtype=float)
    want = solve_mix(np.array(rec["excess"]), gains, se, cfg.lam, cfg.tail_frac, cfg.se_cut,
                     np.array(rec["present"]), owners=rec["owner"]).w
    np.testing.assert_allclose(rec["w"], want, atol=1e-12)
    np.testing.assert_allclose(recompute_w(rec, cfg), rec["w"], atol=1e-12)


def test_server_mix_fills_absent_device_in_round_one_with_zero_excess(tmp_path):
    cfg, recs = _mix_rounds(tmp_path, absent_round=1)
    r1 = recs[0]
    assert r1["present"] == [True, True, True, False, True]
    assert r1["excess"][3] == 0.0                         # never reported: excess 0, not NaN
    assert 3 in r1["used_rows"]                           # the row was filled, not dropped
    assert "dropped absent rows" not in r1["note"]
    _check_replay(r1, cfg)
    assert recs[1]["excess"][3] != 0.0                    # measured once it reports
    assert r1["realised"][3] is None and r1["realised"][2] is not None


def test_server_mix_fills_absent_device_from_last_excess(tmp_path):
    cfg, recs = _mix_rounds(tmp_path, absent_round=3)
    r2, r3 = recs[1], recs[2]
    assert r3["present"] == [True, True, True, False, True]
    assert r2["excess"][3] != 0 and r3["excess"][3] == r2["excess"][3]   # last value passed
    assert r3["verify"][3] is None
    assert r2["realised"][3] is None and r2["realised"][2] is not None   # needs round 3's monitor
    _check_replay(r3, cfg)
    assert "dropped absent rows" not in r3["note"]     # the absent row was filled, not dropped


def _inject(fail):
    """ClientApp wrapper: ``fail(message, context, inner)`` may return a replacement reply."""
    def wrap(app):
        def call(message, context):
            out = fail(message, context, app)
            return out if out is not None else app(message, context)
        return call
    return wrap


def _is(message, context, kind, rnd, idx):
    return (message.metadata.message_type == kind and message.metadata.group_id == str(rnd)
            and int(context.node_config["device-idx"]) == idx)


def test_error_reply_in_round_two_marks_device_absent(tmp_path, tiny_factory):
    cfg = RunConfig(name="f", seed=100, rounds=3, lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))

    def fail(message, context, inner):
        if _is(message, context, "evaluate", 2, 3):
            return Message(Error(code=0, reason="injected failure"), reply_to=message)
        return None

    f = run_flower_simulation(cfg, tiny_factory, wrap_client=_inject(fail))
    recs = read_audit(f / "audit.jsonl")
    assert recs[0]["present"] == [True] * 5 and recs[2]["present"] == [True] * 5
    r1, r2 = recs[0], recs[1]
    assert r2["present"] == [True, True, True, False, True]
    assert r2["excess"][3] == r1["excess"][3]
    assert r2["verify"][3] is None and r2["verify"][2] is not None
    assert r2["realised"][3] is None and r1["realised"][3] is None   # monitor missing in round 2
    assert "device 3 failed (injected failure)" in r2["note"]
    np.testing.assert_allclose(recompute_w(r2, cfg), r2["w"], atol=1e-9)
    assert len(json.loads((f / "metrics.jsonl").read_text().splitlines()[-1])["test_loss"]) == 5
    with pytest.raises(RuntimeError, match="strict mode"):
        run_flower_simulation(dataclasses.replace(cfg, name="s"), tiny_factory,
                              wrap_client=_inject(fail), strict=True)


def test_wrong_shape_score_row_and_delta_are_absent_not_fatal(tmp_path, tiny_factory):
    cfg = RunConfig(name="f", seed=100, rounds=2, lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))

    def fail(message, context, inner):
        if _is(message, context, "evaluate", 1, 2):
            reply = inner(message, context)
            row = ScoreRow(base_loss=1.0, gains=np.zeros(7), se=np.zeros(7))
            reply.content["score"] = score_row_record(row)
            return reply
        if _is(message, context, "train", 2, 1):
            reply = inner(message, context)
            reply.content["update"] = ArrayRecord({"delta": Array(np.zeros(3, dtype=np.float32))})
            return reply
        return None

    f = run_flower_simulation(cfg, tiny_factory, wrap_client=_inject(fail))
    r1, r2 = read_audit(f / "audit.jsonl")
    assert r1["present"][2] is False and "device 2 sent gains of shape (7,) and se of shape (7,), expected (2,)" in r1["note"]
    assert "dropped proposal of shape (3,) from device 1" in r2["note"]
    assert len(r2["w"]) == 1


def test_split_hash_mismatch_aborts(tmp_path, tiny_factory):
    cfg = RunConfig(name="f", seed=100, rounds=1, infer_quant="fp32", out_dir=str(tmp_path))

    def fail(message, context, inner):
        if message.metadata.message_type == "query.hello" and context.node_config["device-idx"] == 4:
            reply = inner(message, context)
            reply.content["node"]["split-hash"] = "0" * 16
            return reply
        return None

    with pytest.raises(RuntimeError, match="device 4 holds different data rows"):
        run_flower_simulation(cfg, tiny_factory, wrap_client=_inject(fail))


def test_nodes_jsonl_not_appended_across_reruns(tmp_path, tiny_factory):
    cfg = RunConfig(name="f", seed=100, rounds=1, infer_quant="fp32", out_dir=str(tmp_path))
    f = run_flower_simulation(cfg, tiny_factory)
    first = len((f / "nodes.jsonl").read_text().splitlines())
    run_flower_simulation(cfg, tiny_factory)
    assert len((f / "nodes.jsonl").read_text().splitlines()) == first
    assert len(read_audit(f / "audit.jsonl")) == 1
    (f / "nodes.jsonl").write_text("stale\n")
    run(cfg, tiny_factory)                     # the engine clears it too
    assert not (f / "nodes.jsonl").exists()


def test_start_rejects_unsupported_hooks(tmp_path):
    s = RefereeStrategy(RunConfig(name="x", seed=200), tmp_path, np.random.default_rng(0))
    for kw in ({"evaluate_fn": lambda r, a: None}, {"should_stop": lambda r, res: False}):
        with pytest.raises(ValueError, match="does not support"):
            s.start(None, ArrayRecord(), **kw)


# ---- node data: partition first, tokenise only this device's rows, disk cache ----

class _CharTokenizer:
    name_or_path = "char-test"
    bos_token_id = 2

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3 + (ord(c) % 90) for c in text]}


def _fake_agnews(n=900):
    from datasets import Dataset, DatasetDict

    rng = np.random.default_rng(7)
    words = ["alpha", "beta", "gamma", "delta", "omega", "sigma"]
    texts = [" ".join(rng.choice(words, size=rng.integers(2, 30))) for _ in range(n)]
    labels = rng.integers(0, 4, n).tolist()
    return DatasetDict({"train": Dataset.from_dict({"text": texts, "label": labels}),
                        "test": Dataset.from_dict({"text": texts[:50], "label": labels[:50]})})


def test_node_datasets_match_full_build_and_cache(tmp_path, monkeypatch):
    import referee.data as data
    import referee.engine as engine

    raw = _fake_agnews()
    monkeypatch.setattr(data, "_hf_agnews", lambda: raw)
    cfg = RunConfig(name="x", seed=200, max_train=600, max_test=40, max_len=24)
    tok = _CharTokenizer()

    class Fac:  # the engine's full-data path with the same tokenizer
        label_ids, pad_token_id = [10, 11, 12, 13], 1

        def data(self, c):
            return data.load_agnews(c, tok)

    _, train_ds, parts, labels = engine._load_partition(cfg, Fac())
    def same(a, b):  # every column, every row
        assert a.column_names == b.column_names
        assert all(a[c] == b[c] for c in a.column_names)

    for idx in (0, 1, 3):
        ref = engine._make_device(cfg, idx, train_ds, parts[idx], None, Fac(), labels)
        nd = data.node_datasets(cfg, idx, tok, cache_dir=tmp_path)
        same(nd["val"], ref.val)
        same(nd["test"], ref.test)
        assert nd["n_train"] == ref.n_train and nd["split_hash"] == ref.split_hash
        if idx < cfg.n_trainers:
            same(nd["train"], ref.train)
        else:
            assert nd["train"] is None

        class Boom:  # a cache hit must not touch the raw data again
            def __getattr__(self, name):
                raise AssertionError("raw data used on a cache hit")

            def __len__(self):
                raise AssertionError("raw data used on a cache hit")

        again = data.node_datasets(cfg, idx, tok, raw_train=Boom(), cache_dir=tmp_path)
        same(again["val"], ref.val)
        same(again["test"], ref.test)
        assert again["split_hash"] == ref.split_hash
    other = data.node_cache_key(dataclasses.replace(cfg, max_len=32), 0, tok)
    assert other != data.node_cache_key(cfg, 0, tok)
    assert data.node_cache_key(dataclasses.replace(cfg, rounds=3, lr=1.0), 0, tok) == \
        data.node_cache_key(cfg, 0, tok)
    assert not list(Path(tmp_path).glob(".*.tmp"))


def test_error_reply_in_round_one_fills_zero_excess_and_reference_is_b0(tmp_path, tiny_factory):
    cfg = RunConfig(name="f", seed=100, rounds=2, lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))

    def fail(message, context, inner):
        if _is(message, context, "evaluate", 1, 3):
            return Message(Error(code=0, reason="injected failure"), reply_to=message)
        return None

    f = run_flower_simulation(cfg, tiny_factory, wrap_client=_inject(fail))
    r1, r2 = read_audit(f / "audit.jsonl")
    assert r1["present"][3] is False and r1["excess"][3] == 0.0 and 3 in r1["used_rows"]
    assert "dropped absent rows" not in r1["note"] and "device 3 failed" in r1["note"]
    np.testing.assert_allclose(recompute_w(r1, cfg), r1["w"], atol=1e-9)
    # device 3's reference is its monitor loss at b_0 (from hello), not its first report
    e = read_audit(run(dataclasses.replace(cfg, name="e"), tiny_factory) / "audit.jsonl")
    ref3 = e[0]["monitor_loss"][3]
    assert r2["excess"][3] == pytest.approx(r2["monitor_loss"][3] - ref3, abs=1e-12)


# ---- node timeouts, rejoin, hello checks (final-review fix wave B) ----

def test_vanished_node_is_absent_at_once_and_restarted_node_rejoins(tmp_path, tiny_factory):
    import time

    from referee.flower_app.simulation import node_ids_for

    cfg = RunConfig(name="v", seed=100, rounds=4, lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))
    node3 = next(nid for nid, idx in node_ids_for(cfg.n_devices).items() if idx == 3)
    node2 = next(nid for nid, idx in node_ids_for(cfg.n_devices).items() if idx == 2)
    ttls = []

    def spy(message, context, inner):
        ttls.append(message.metadata.ttl)
        return None

    events = {1: lambda g: g.drop_node(node3),                 # device 3's SuperNode dies
              2: lambda g: (g.add_node(5555, 3),               # ... and restarts with a new id
                            g.add_node(6666, 2))}              # a stray node claims live device 2
    t0 = time.monotonic()
    f = run_flower_simulation(cfg, tiny_factory, wrap_client=_inject(spy), grid_events=events,
                              timeout=600.0)
    assert time.monotonic() - t0 < 300                         # never waits for the 600 s timeout
    assert ttls and set(ttls) == {600.0}
    recs = read_audit(f / "audit.jsonl")
    assert [r["present"][3] for r in recs] == [True, False, True, True]
    assert "device 3 failed (The destination node is unavailable.)" in recs[1]["note"]
    assert "device 3 rejoined as node 5555" in recs[2]["note"]
    assert "node 6666 claims device 2" in recs[2]["note"] and recs[2]["present"][2] is True
    assert recs[1]["excess"][3] == recs[0]["excess"][3]        # fill rule while away
    for rec in recs:
        np.testing.assert_allclose(recompute_w(rec, cfg), rec["w"], atol=1e-9)
    nodes = json.loads((f / "nodes.json").read_text())
    assert nodes["3"]["node_id"] == 5555 and nodes["3"]["joined_round"] == 3
    assert nodes["2"]["node_id"] == node2
    hello = [json.loads(l) for l in open(f / "nodes.jsonl") if '"hello"' in l]
    assert {(h["round"], h["device"]) for h in hello} >= {(0, i) for i in range(5)} | {(3, 3)}
    assert all(h["quant"] == "fp32" and h["torch_device"] == "cpu" for h in hello)


def test_rejoin_with_wrong_tokens_is_refused_once(tmp_path, tiny_factory):
    from referee.flower_app.simulation import node_ids_for

    cfg = RunConfig(name="r", seed=100, rounds=4, lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))
    node3 = next(nid for nid, idx in node_ids_for(cfg.n_devices).items() if idx == 3)
    hellos = []

    def bad_tokens(message, context, inner):
        if message.metadata.message_type == "query.hello" and context.node_id == 7777:
            hellos.append(message.metadata.group_id)
            reply = inner(message, context)
            reply.content["node"]["token-fp"] = "f" * 16
            return reply
        return None

    events = {1: lambda g: (g.drop_node(node3), g.add_node(7777, 3))}
    f = run_flower_simulation(cfg, tiny_factory, wrap_client=_inject(bad_tokens), grid_events=events)
    recs = read_audit(f / "audit.jsonl")
    assert "node 7777 refused: device 3 tokenises its rows differently" in recs[1]["note"]
    assert hellos == ["2"]                                     # not asked again
    assert [r["present"][3] for r in recs] == [True, False, False, False]


def test_token_fingerprint_mismatch_at_connect_aborts(tmp_path, tiny_factory):
    cfg = RunConfig(name="t", seed=100, rounds=1, infer_quant="fp32", out_dir=str(tmp_path))

    def fail(message, context, inner):
        if message.metadata.message_type == "query.hello" and context.node_config["device-idx"] == 1:
            reply = inner(message, context)
            reply.content["node"]["token-fp"] = "0" * 16
            return reply
        return None

    with pytest.raises(RuntimeError, match="device 1 tokenises its rows differently"):
        run_flower_simulation(cfg, tiny_factory, wrap_client=_inject(fail))


def test_malformed_realised_and_score_replies_are_absent(tmp_path, tiny_factory):
    from flwr.app import MetricRecord, RecordDict

    cfg = RunConfig(name="m", seed=100, rounds=2, lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))

    def fail(message, context, inner):
        if _is(message, context, "query.realised", 1, 2):
            return Message(RecordDict({"metrics": MetricRecord({"other": 1.0})}), reply_to=message)
        if _is(message, context, "query.realised", 2, 4):            # last round: no monitor-loss
            reply = inner(message, context)
            del reply.content["metrics"]["monitor-loss"]
            return reply
        if _is(message, context, "evaluate", 2, 1):
            reply = inner(message, context)
            reply.content["score"]["base-loss"] = Array(np.zeros(0, dtype=np.float64))
            return reply
        return None

    f = run_flower_simulation(cfg, tiny_factory, wrap_client=_inject(fail))
    r1, r2 = read_audit(f / "audit.jsonl")
    assert r1["verify"][2] is None and r1["verify"][0] is not None
    assert "realised: malformed reply from device 2" in r1["realised_note"]
    assert r2["present"][1] is False and "score: malformed reply from device 1" in r2["note"]
    assert r2["realised"][4] is None and r2["realised"][0] is not None
    assert "realised: malformed reply from device 4" in r2["realised_note"]
    with pytest.raises(RuntimeError, match="strict mode"):
        run_flower_simulation(dataclasses.replace(cfg, name="s"), tiny_factory,
                              wrap_client=_inject(fail), strict=True)


def test_bool_run_config_values_are_parsed_strictly():
    from referee.flower_app.server_app import config_from_run_config, parse_bool

    assert parse_bool(True, "k") is True and parse_bool("false", "k") is False
    assert parse_bool(" TRUE ", "k") is True
    for bad in ("yes", "0", 1, None):
        with pytest.raises(ValueError, match="true or false"):
            parse_bool(bad, "k")
    with pytest.raises(ValueError, match="reserved"):
        config_from_run_config({"name": "x", "seed": 5, "allow-reserved-seed": "false"})
    assert config_from_run_config({"name": "x", "seed": 5, "allow-reserved-seed": "true"}).seed == 5


def test_stats_include_cuda_peaks_when_cuda_is_used(monkeypatch):
    import referee.flower_app.client as client

    assert "cuda-max-allocated-mb" not in client._stats(0.0, 0.0) or torch.cuda.is_initialized()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 3 * 1024 * 1024)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 4 * 1024 * 1024)
    s = client._stats(1.0, 2.0)
    assert s["cuda-max-allocated-mb"] == 3.0 and s["cuda-max-reserved-mb"] == 4.0


# ---- residual fixes: rejoin must match setup; refused hellos are not retried ----

@pytest.mark.parametrize("key,value,text", [("quant", "4bit", "quant='fp32'"),
                                            ("torch-device", "cuda", "torch_device='cpu'")])
def test_rejoin_with_different_setup_is_refused_once(tmp_path, tiny_factory, key, value, text):
    from referee.flower_app.simulation import node_ids_for

    cfg = RunConfig(name="q", seed=100, rounds=4, lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))
    node3 = next(nid for nid, idx in node_ids_for(cfg.n_devices).items() if idx == 3)
    hellos = []

    def other_setup(message, context, inner):
        if message.metadata.message_type == "query.hello" and context.node_id == 7777:
            hellos.append(message.metadata.group_id)
            reply = inner(message, context)
            reply.content["node"][key] = value
            return reply
        return None

    events = {1: lambda g: (g.drop_node(node3), g.add_node(7777, 3))}
    f = run_flower_simulation(cfg, tiny_factory, wrap_client=_inject(other_setup), grid_events=events)
    recs = read_audit(f / "audit.jsonl")
    assert f"node 7777 refused: device 3 ran with {text}" in recs[1]["note"]
    assert "not asked again" in recs[1]["note"]
    assert hellos == ["2"]
    assert [r["present"][3] for r in recs] == [True, False, False, False]
    assert json.loads((f / "nodes.json").read_text())["3"]["node_id"] == node3


def test_failed_or_duplicate_hello_is_not_retried(tmp_path, tiny_factory):
    cfg = RunConfig(name="d", seed=100, rounds=4, lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))
    hellos = []

    def spy(message, context, inner):
        if message.metadata.message_type == "query.hello" and context.node_id in (8888, 9999):
            hellos.append((context.node_id, message.metadata.group_id))
            if context.node_id == 9999:
                return Message(Error(code=2, reason="injected hello failure"), reply_to=message)
        return None

    events = {1: lambda g: (g.add_node(8888, 2), g.add_node(9999, 4))}
    f = run_flower_simulation(cfg, tiny_factory, wrap_client=_inject(spy), grid_events=events)
    recs = read_audit(f / "audit.jsonl")
    assert sorted(hellos) == [(8888, "2"), (9999, "2")]        # one attempt each
    note = recs[1]["note"]
    assert "node 8888 claims device 2" in note and "new node 9999 failed (injected hello failure)" in note
    assert note.count("not asked again") == 2
    assert all("8888" not in r["note"] and "9999" not in r["note"] for r in recs[2:])
    assert all(r["present"] == [True] * 5 for r in recs)


def test_silent_new_node_is_retried_every_round(tmp_path, tiny_factory):
    cfg = RunConfig(name="s", seed=100, rounds=4, lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))

    def hang(g):
        g.add_node(4444, 3)
        g.silent.add(4444)

    f = run_flower_simulation(cfg, tiny_factory, grid_events={1: hang}, timeout=0.3)
    recs = read_audit(f / "audit.jsonl")
    for r in recs[1:]:
        assert "new node 4444 did not answer within 0.3 s; will retry" in r["note"]
    assert all(r["present"] == [True] * 5 for r in recs)
