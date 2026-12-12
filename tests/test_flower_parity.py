import dataclasses

import numpy as np

from referee.audit import read_audit
from referee.config import RunConfig
from referee.engine import run
from referee.flower_app import run_flower_simulation


def test_flower_simulation_matches_engine(tmp_path, tiny_factory):
    cfg = RunConfig(name="e", seed=100, rounds=3, infer_quant="fp32", out_dir=str(tmp_path))
    e = run(cfg, tiny_factory)
    f = run_flower_simulation(dataclasses.replace(cfg, name="f"), tiny_factory)   # from referee.flower_app
    ea, fa = read_audit(e / "audit.jsonl"), read_audit(f / "audit.jsonl")
    assert all(np.allclose(x["w"], y["w"], atol=1e-4) for x, y in zip(ea, fa))


# ---- extra tests ----

import json  # noqa: E402
import tomllib  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
from flwr.app import ArrayRecord, Context, Message, RecordDict  # noqa: E402
from flwr.supercore.task_identity import TaskIdentity  # noqa: E402

from referee.engine import build_devices, build_node_device  # noqa: E402
from referee.flower_app.client import make_client_app  # noqa: E402
from referee.flower_app.payload import (TRAIN, cfg_record, index_record,  # noqa: E402
                                        record_cfg, record_score_row, record_vectors,
                                        score_row_record, vec_to_array, vectors_record)
from referee.flower_app.server_app import config_from_run_config  # noqa: E402
from referee.flower_app.simulation import _server_identity  # noqa: E402
from referee.model import get_b  # noqa: E402
from referee.score import ScoreRow  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _metrics(d):
    return [json.loads(line) for line in open(d / "metrics.jsonl")]


def _assert_same_run(e, f):
    ea, fa = read_audit(e / "audit.jsonl"), read_audit(f / "audit.jsonl")
    assert len(ea) == len(fa) > 0
    for x, y in zip(ea, fa):
        for key in ("w", "excess", "gains", "se", "loo", "realised", "verify", "monitor_loss",
                    "own_weight", "objective", "proposer_norms"):
            np.testing.assert_allclose(np.asarray(x[key], dtype=float),
                                       np.asarray(y[key], dtype=float), atol=1e-9, err_msg=key)
        for key in ("present", "note", "owner", "used_rows"):
            assert x[key] == y[key], key
    em, fm = _metrics(e), _metrics(f)
    assert [m["round"] for m in em] == [m["round"] for m in fm]
    for x, y in zip(em, fm):
        np.testing.assert_allclose(x["test_loss"], y["test_loss"], atol=1e-6)
        np.testing.assert_allclose(x["test_acc"], y["test_acc"], atol=1e-6)


@pytest.mark.parametrize("arm", ["referee", "referee_trainers_only", "fedavg", "uniform",
                                 "superquantile", "superquantile_referee"])
def test_every_arm_matches_engine(tmp_path, tiny_factory, arm):
    cfg = RunConfig(name="e", seed=100, rounds=3, arm=arm, lr=1e-2, infer_quant="fp32",
                    out_dir=str(tmp_path))
    e = run(cfg, tiny_factory)
    f = run_flower_simulation(dataclasses.replace(cfg, name="f"), tiny_factory)
    _assert_same_run(e, f)
    assert RunConfig.from_json(f / "config.json") == dataclasses.replace(cfg, name="f")


def test_reply_arrival_order_does_not_matter(tmp_path, tiny_factory):
    cfg = RunConfig(name="e", seed=101, rounds=2, lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))
    e = run(cfg, tiny_factory)
    f = run_flower_simulation(dataclasses.replace(cfg, name="f"), tiny_factory, reply_order_seed=3)
    _assert_same_run(e, f)
    nodes = [json.loads(line) for line in open(f / "nodes.jsonl")]
    assert {(n["round"], n["phase"]) for n in nodes} >= {(1, "train"), (1, "score"), (1, "realised")}
    assert sorted(n["device"] for n in nodes if n["round"] == 1 and n["phase"] == "score") == list(range(5))


def test_inference_only_client_returns_no_update(tiny_factory):
    cfg = RunConfig(name="x", seed=100, infer_quant="fp32")
    devices = build_devices(cfg, tiny_factory)
    app = make_client_app(lambda _cfg, ctx: devices[int(ctx.node_config["device-idx"])])
    b = get_b(devices[0].model)
    content = RecordDict({"cfg": cfg_record(cfg), "global": ArrayRecord({"b": vec_to_array(b)}),
                          "draw": index_record(**{"train-idx": np.zeros((1, 4), dtype=np.int64)})})
    with _server_identity():
        msg = Message(content, 7, TRAIN)
        msg.metadata.__dict__["_message_id"] = "m1"
        ctx = Context(run_id=0, node_id=7, node_config={"device-idx": 4}, state=RecordDict(),
                      run_config={})
        reply = app(msg, ctx)
    assert len(reply.content["update"]) == 0
    assert reply.content["metrics"]["num-examples"] == 0


def test_score_row_and_vectors_round_trip_exactly():
    row = ScoreRow(base_loss=1.2345678901234567, gains=np.array([0.1, -1e-12, 0.0, np.nan]),
                   se=np.array([1e-3, 2.5, 0.0, np.nan]))
    back = record_score_row(score_row_record(row))
    assert back.base_loss == row.base_loss
    np.testing.assert_array_equal(back.gains, row.gains)
    np.testing.assert_array_equal(back.se, row.se)
    assert back.gains.dtype == np.float64
    vs = [torch.randn(37), torch.full((37,), float("inf")), torch.zeros(37)]
    for a, b in zip(vs, record_vectors(vectors_record(vs))):
        assert b.dtype == torch.float32 and torch.equal(a, b)
    assert record_vectors(vectors_record([])) == []
    cfg = RunConfig(name="c", seed=200, local_steps=[3, 4])
    assert record_cfg(RecordDict({"cfg": cfg_record(cfg)})) == cfg


def test_node_device_matches_build_devices(tiny_factory):
    cfg = RunConfig(name="x", seed=100, infer_quant="fp32")
    devices = build_devices(cfg, tiny_factory)
    for idx in (0, 4):
        d = build_node_device(cfg, idx, tiny_factory)
        ref = devices[idx]
        assert (d.idx, d.is_trainer, d.n_train) == (ref.idx, ref.is_trainer, ref.n_train)
        assert d.val["input_ids"] == ref.val["input_ids"]
        assert d.test["label"] == ref.test["label"]
        assert (d.train is None) == (ref.train is None)
        assert d.model is not ref.model
    with pytest.raises(ValueError):
        build_node_device(cfg, 5, tiny_factory)
    with pytest.raises(ValueError):
        build_node_device(dataclasses.replace(cfg, infer_quant="4bit"), 4, tiny_factory)


def test_server_identity_is_restored():
    before = TaskIdentity._run_id
    with _server_identity():
        assert TaskIdentity.run_id == 0
    assert TaskIdentity._run_id == before


def test_pyproject_flower_app_config_is_valid():
    from flwr.common.config import validate_config

    conf = tomllib.loads((ROOT / "pyproject.toml").read_text())
    ok, errors, _warnings = validate_config(conf, check_module=True, project_dir=ROOT)
    assert ok, errors
    assert "flwr==1.44.0" in conf["project"]["dependencies"]
    cfg = config_from_run_config(conf["tool"]["flwr"]["app"]["config"])
    assert cfg.seed == 200 and cfg.n_devices == 5 and cfg.local_steps is None


def test_run_config_parsing_and_reserved_seeds():
    cfg = config_from_run_config({"name": "x", "seed": 201, "rounds": 5, "local-steps": "20,10",
                                  "lr": 1, "infer-quant": "fp32", "timeout": 10.0})
    assert cfg == RunConfig(name="x", seed=201, rounds=5, local_steps=[20, 10], lr=1.0,
                            infer_quant="fp32")
    for seed in (5, 100):
        with pytest.raises(ValueError, match="reserved"):
            config_from_run_config({"name": "x", "seed": seed})
    assert config_from_run_config({"name": "x", "seed": 5, "allow-reserved-seed": True}).seed == 5
    with pytest.raises(ValueError, match="unknown"):
        config_from_run_config({"name": "x", "seed": 200, "bogus": 1})


def test_flower_refuses_a_scripted_outage():
    # nodes drop out for real in the Flower app; --drop is simulation-only and must not be ignored silently
    assert config_from_run_config({"name": "x", "seed": 200, "drop": ""}).drop == ""
    with pytest.raises(ValueError, match="simulation"):
        config_from_run_config({"name": "x", "seed": 200, "drop": "2:3"})


def test_every_run_config_key_is_declared_for_flwr_run_overrides():
    from flwr.common.config import fuse_dicts

    conf = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["flwr"]["app"]["config"]
    fields = {f.name.replace("_", "-") for f in dataclasses.fields(RunConfig)}
    assert set(conf) == fields | {"timeout", "wait-for-nodes", "allow-reserved-seed", "strict"}
    defaults = RunConfig(name="flower-mv5", seed=200)
    assert config_from_run_config(conf) == defaults        # pyproject values = RunConfig defaults
    fused = fuse_dicts(conf, {"lam": 2.0, "strict": True, "rounds": 5})   # what flwr run does
    assert config_from_run_config(fused).lam == 2.0
    with pytest.raises(ValueError):
        fuse_dicts(conf, {"not-a-key": 1})
