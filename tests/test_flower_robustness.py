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
    assert r1["present"][2] is False and "device 2 scored 7 proposals, expected 2" in r1["note"]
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
