import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from referee.audit import read_audit, recompute_w
from referee.config import RunConfig
from referee.engine import run

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"_script_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tiny_run_writes_logs_and_converges(tmp_path, tiny_factory):
    cfg = RunConfig(name="t", seed=100, rounds=6, n_trainers=2, n_infer_only=3,
                    lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))
    d = run(cfg, base_factory=tiny_factory)
    m = [json.loads(l) for l in open(d / "metrics.jsonl")]
    assert len(m) == 7 and len(m[0]["test_loss"]) == 5
    assert np.mean(m[-1]["test_loss"]) < np.mean(m[0]["test_loss"])
    assert len(read_audit(d / "audit.jsonl")) == 6

def test_same_seed_same_result(tmp_path, tiny_factory):
    a = run(RunConfig(name="a", seed=100, rounds=3, infer_quant="fp32", out_dir=str(tmp_path)), tiny_factory)
    b = run(RunConfig(name="b", seed=100, rounds=3, infer_quant="fp32", out_dir=str(tmp_path)), tiny_factory)
    load = lambda d: [json.loads(l)["test_loss"] for l in open(d / "metrics.jsonl")]
    assert load(a) == load(b)

@pytest.mark.parametrize("arm", ["fedavg", "uniform", "referee", "referee_trainers_only"])
def test_every_arm_runs(tmp_path, tiny_factory, arm):
    run(RunConfig(name=arm, seed=100, rounds=2, arm=arm, infer_quant="fp32", out_dir=str(tmp_path)), tiny_factory)


# ---- extra tests ----

@pytest.mark.parametrize("arm", ["referee", "referee_trainers_only"])
def test_audit_replays_and_has_realised(tmp_path, tiny_factory, arm):
    cfg = RunConfig(name=arm, seed=100, rounds=3, arm=arm, lr=1e-2, infer_quant="fp32",
                    out_dir=str(tmp_path))
    d = run(cfg, base_factory=tiny_factory)
    recs = read_audit(d / "audit.jsonl")
    assert [r["round"] for r in recs] == [1, 2, 3]
    for rec in recs:
        np.testing.assert_allclose(recompute_w(rec, cfg), rec["w"], atol=1e-6)
        assert len(rec["realised"]) == cfg.n_devices
        assert all(v is not None for v in rec["realised"])
        assert len(rec["excess"]) == cfg.n_devices
        assert np.asarray(rec["gains"]).shape == (cfg.n_devices, len(rec["w"]))
        assert len(rec["predicted"]) == cfg.n_devices
    assert recs[0]["excess"] == [0.0] * cfg.n_devices  # reference loss is round 1's base loss


def test_config_and_round_zero_metrics(tmp_path, tiny_factory):
    cfg = RunConfig(name="c", seed=7, rounds=1, infer_quant="fp32", out_dir=str(tmp_path))
    d = run(cfg, base_factory=tiny_factory)
    assert RunConfig.from_json(d / "config.json") == cfg
    m = [json.loads(l) for l in open(d / "metrics.jsonl")]
    assert [x["round"] for x in m] == [0, 1]
    assert m[0]["seconds"] == 0.0 and m[1]["seconds"] > 0
    assert all(0.0 <= a <= 1.0 for a in m[1]["test_acc"])
    run(cfg, base_factory=tiny_factory)  # rerun overwrites instead of appending
    assert len(open(d / "metrics.jsonl").readlines()) == 2
    assert len(read_audit(d / "audit.jsonl")) == 1


def test_quantised_infer_model_rejected_with_factory(tmp_path, tiny_factory):
    with pytest.raises(ValueError):
        run(RunConfig(name="q", seed=7, rounds=1, infer_quant="4bit", out_dir=str(tmp_path)), tiny_factory)


def test_plot_curves_writes_png(tmp_path, tiny_factory):
    d = run(RunConfig(name="p", seed=7, rounds=2, infer_quant="fp32", out_dir=str(tmp_path)), tiny_factory)
    _load_script("plot_curves").main([str(d)])
    assert (d / "curves.png").stat().st_size > 0


@pytest.mark.parametrize("seed", [5, 100])
def test_run_script_refuses_reserved_seeds(seed, tmp_path):
    mod = _load_script("run")
    with pytest.raises(SystemExit) as e:
        mod.main(["--name", "x", "--seed", str(seed), "--out-dir", str(tmp_path)])
    assert e.value.code not in (0, None)
    assert not (tmp_path / "x").exists()


def test_run_script_parses_flags_and_config(tmp_path):
    mod = _load_script("run")
    cfg = mod.parse_config(["--name", "x", "--seed", "200", "--local-steps", "20,10",
                            "--lr", "0.001", "--arm", "uniform"])
    assert cfg == RunConfig(name="x", seed=200, local_steps=[20, 10], lr=1e-3, arm="uniform")
    p = tmp_path / "c.json"
    cfg.to_json(p)
    assert mod.parse_config(["--config", str(p)]) == cfg
