import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from referee.score import ScoreRow

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"_script_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_ac = _load_script("agreement_check")
agreement = _ac.agreement


def test_agreement_of_identical_rows_is_perfect():
    rows = [ScoreRow(1.0, np.array([0.3, -0.1, 0.2]), np.full(3, 0.05)) for _ in range(4)]
    a = agreement(rows, rows)
    assert a["spearman"] == 1.0 and a["mean_abs_diff"] == 0 and a["ratio"] == 0


def test_agreement_detects_reversed_ranking():
    a = [ScoreRow(1.0, np.array([0.3, 0.2, 0.1]), np.full(3, 0.05))]
    b = [ScoreRow(1.0, np.array([0.1, 0.2, 0.3]), np.full(3, 0.05))]
    assert agreement(a, b)["spearman"] == -1.0


def test_constant_gain_batch_is_skipped():
    se = np.full(3, 0.05)
    a = [ScoreRow(1.0, np.array([0.1, 0.1, 0.1]), se), ScoreRow(1.0, np.array([0.3, 0.2, 0.1]), se)]
    b = [ScoreRow(1.0, np.array([0.3, 0.2, 0.1]), se), ScoreRow(1.0, np.array([0.3, 0.2, 0.1]), se)]
    assert agreement(a, b)["spearman"] == 1.0


def test_all_constant_gives_nan_spearman():
    se = np.full(2, 0.05)
    a = [ScoreRow(1.0, np.array([0.1, 0.1]), se)]
    out = agreement(a, a)
    assert math.isnan(out["spearman"])


def test_ratio_and_diff_hand_example():
    a = [ScoreRow(1.0, np.array([0.2, -0.4]), np.array([0.1, 0.3]))]
    b = [ScoreRow(1.0, np.array([0.1, -0.2]), np.array([0.5, 0.5]))]
    out = agreement(a, b)
    assert out["mean_abs_diff"] == pytest.approx(0.15)
    assert out["mean_abs_gain"] == pytest.approx(0.3)
    assert out["mean_se"] == pytest.approx(0.2)
    assert out["ratio"] == pytest.approx(0.5)
    assert all(type(v) is float for v in out.values())


def test_ratio_zero_gain_cases():
    se = np.zeros(2)
    z = [ScoreRow(1.0, np.zeros(2), se)]
    assert agreement(z, z)["ratio"] == 0
    nz = [ScoreRow(1.0, np.array([0.1, 0.2]), se)]
    assert math.isnan(agreement(z, nz)["ratio"])


@pytest.mark.parametrize("seed", ["5", "100"])
def test_seed_guard_refuses_reserved(seed, capsys, monkeypatch):
    import torch

    def boom():
        raise AssertionError("CUDA checked before seed guard")

    monkeypatch.setattr(torch.cuda, "is_available", boom)
    with pytest.raises(SystemExit) as e:
        _ac.main(["--seed", seed])
    assert e.value.code != 0
    assert "reserved" in capsys.readouterr().err


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_exact_one_and_minus_one(k):
    g = np.arange(k, dtype=float) * 0.1
    mk = lambda v: [ScoreRow(1.0, v, np.full(k, 0.05))]
    assert agreement(mk(g), mk(g))["spearman"] == 1.0
    assert agreement(mk(g), mk(g[::-1].copy()))["spearman"] == -1.0


def test_decision_rule():
    assert _ac.decide({"spearman": 0.9, "ratio": 0.3}, 64)["action"] == "keep 4bit with score_batch >= 64"
    assert _ac.decide({"spearman": 0.7, "ratio": 0.3}, 64)["action"] == "rerun with --score-batch 128"
    assert _ac.decide({"spearman": 0.9, "ratio": 0.6}, 64)["action"].startswith("rerun")
    d = _ac.decide({"spearman": 0.9, "ratio": 0.3}, 128)
    assert d["passed"] and d["score_batch"] == 128 and d["action"].endswith(">= 128")
    for sb in (128, 256):
        d = _ac.decide({"spearman": 0.5, "ratio": 0.9}, sb)
        assert not d["passed"] and d["action"] == "set infer_quant='8bit' in referee/config.py"


def test_default_out_names_the_score_batch():
    assert _ac.default_out(128) == ROOT / "docs" / "midway" / "agreement_sb128.json"
    assert _ac._parser().parse_args(["--seed", "200"]).out is None


def test_peak_mem_parses_mode_without_running():
    import os

    before = os.environ.get("CUDA_VISIBLE_DEVICES")
    pm = _load_script("peak_mem")
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == before
    assert pm.parse_args(["train"]).mode == "train"
    assert pm.parse_args(["score", "--steps", "3"]).steps == 3
    with pytest.raises(SystemExit):
        pm.parse_args(["bogus"])
    assert "torch" not in pm.__dict__


def test_main_end_to_end_offline(tmp_path, tiny_factory, tiny_base_factory, monkeypatch):
    import dataclasses
    import json

    import torch

    import referee.engine as engine
    import referee.model as rmodel

    orig_devices, orig_build = engine.build_devices, rmodel.build_model
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        engine, "build_devices",
        lambda cfg: orig_devices(dataclasses.replace(cfg, infer_quant="fp32"), tiny_factory))
    monkeypatch.setattr(
        rmodel, "build_model",
        lambda quant="fp32", device="cpu", base=None, a_seed=0:
            orig_build("fp32", "cpu", base=tiny_base_factory(), a_seed=a_seed))
    monkeypatch.setattr(_ac, "_require_4bit", lambda model: None)

    monkeypatch.setattr(_ac, "ROOT", tmp_path)             # keep the per-batch record out of the repo
    out = tmp_path / "agreement.json"
    _ac.main(["--seed", "200", "--rounds", "1", "--n-batches", "2", "--out", str(out)])
    res = json.loads(out.read_text())
    record = tmp_path / "docs" / "midway" / "agreement_sb64.json"
    assert record.read_text() == out.read_text()              # --out adds a copy; record always written
    assert set(res["pairs"]) == {"fp32_gpu_vs_4bit", "fp32_gpu_vs_cpu", "4bit_vs_cpu"}
    assert "action" in res["decision"]
    assert set(res["seconds_per_scoring_pass"]) == {"fp32_gpu", "4bit", "cpu"}
    assert len(res["rows"]["cpu"]) == 1 and len(res["rows"]["cpu"][0]) == 2
    assert len(res["rows"]["cpu"][0][0]["gains"]) == 4


def test_main_writes_default_out_with_score_batch(tmp_path, tiny_factory, tiny_base_factory,
                                                  monkeypatch):
    import dataclasses

    import torch

    import referee.engine as engine
    import referee.model as rmodel

    orig_devices, orig_build = engine.build_devices, rmodel.build_model
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(engine, "build_devices",
                        lambda cfg: orig_devices(dataclasses.replace(cfg, infer_quant="fp32"), tiny_factory))
    monkeypatch.setattr(rmodel, "build_model",
                        lambda quant="fp32", device="cpu", base=None, a_seed=0:
                            orig_build("fp32", "cpu", base=tiny_base_factory(), a_seed=a_seed))
    monkeypatch.setattr(_ac, "_require_4bit", lambda model: None)
    monkeypatch.setattr(_ac, "ROOT", tmp_path)
    res = _ac.main(["--seed", "200", "--rounds", "1", "--n-batches", "1", "--score-batch", "32"])
    out = tmp_path / "docs" / "midway" / "agreement_sb32.json"
    assert out.exists() and res["decision"]["score_batch"] == 32


def test_require_4bit_rejects_fp32(tiny_model):
    with pytest.raises(RuntimeError, match="4-bit"):
        _ac._require_4bit(tiny_model)
