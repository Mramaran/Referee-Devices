"""Step ladder: the referee arms score every proposal at several sizes."""
import json

import numpy as np
import pytest
import torch

from referee.arms import aggregate
from referee.audit import read_audit, recompute_w
from referee.config import RunConfig
from referee.engine import own_columns, round_scales, run
from referee.propose import expand_scales, rescale_to_median
from referee.score import ScoreRow, score_proposals


def test_default_is_full_size_only():
    cfg = RunConfig(name="x", seed=200)
    assert cfg.step_scales == "1" and cfg.scales == (1.0,)


@pytest.mark.parametrize("bad", ["", "0", "1,1", "2", "1,-0.5", "a"])
def test_bad_step_scales_rejected(bad):
    with pytest.raises(ValueError):
        RunConfig(name="x", seed=200, step_scales=bad)


def test_other_arms_ignore_the_ladder():
    assert round_scales(RunConfig(name="x", seed=200, arm="uniform", step_scales="1,0.5")) == (1.0,)
    assert round_scales(RunConfig(name="x", seed=200, arm="referee", step_scales="1,0.5")) == (1.0, 0.5)


def test_expand_scales_order_and_owner():
    a, b = torch.ones(2), 2 * torch.ones(2)
    cols = expand_scales([a, b], (1.0, 0.5))
    assert [c.tolist() for c in cols] == [[1, 1], [.5, .5], [2, 2], [1, 1]]
    assert expand_scales([3, 7], (1.0, 0.5)) == [3, 3, 7, 7]
    assert own_columns([3, 3, 7, 7], 7) == [2, 3] and own_columns([3, 3, 7, 7], 1) is None


def test_own_columns_get_zero_without_forward_pass(tiny_model, make_batch, label_ids):
    from referee.model import get_b
    b0 = get_b(tiny_model)
    d = torch.randn_like(b0) * 0.1
    row = score_proposals(tiny_model, b0, [d, 0.5 * d, d], make_batch(8, 0), label_ids, own_idx=[0, 1])
    assert row.gains[0] == 0 and row.gains[1] == 0 and row.se[0] == 0 and row.gains[2] != 0


def test_overshooting_proposal_is_taken_at_the_smaller_step():
    """Full size hurts the worst-off device, half size helps everyone: without the ladder
    no update, with it exactly the half step is applied."""
    delta = torch.ones(4)
    excess = np.array([0.0, 0.0, 0.0, 1.0])
    z = np.zeros
    full = [ScoreRow(0.0, np.array([g]), z(1)) for g in (0.4, 0.4, 0.4, -0.5)]
    cfg = RunConfig(name="x", seed=200, n_trainers=1, n_infer_only=3)
    upd, mix = aggregate("referee", [delta], [1], full, excess, 1, cfg, owner=[-1])
    assert mix.w.sum() < 1e-9 and float(upd.abs().sum()) == 0
    both = [ScoreRow(0.0, np.array([g, h]), z(2))
            for g, h in ((0.4, 0.3), (0.4, 0.3), (0.4, 0.3), (-0.5, 0.2))]
    upd, mix = aggregate("referee", [delta], [1], both, excess, 1, cfg, owner=[-1, -1],
                         scales=(1.0, 0.5))
    assert mix.w[1] > 0.5
    w_eff = mix.w[0] * 1.0 + mix.w[1] * 0.5
    np.testing.assert_allclose(upd.numpy(), w_eff * np.ones(4), atol=1e-6)
    # the worst-off device's predicted gain is not negative
    assert mix.w @ np.array([-0.5, 0.2]) >= -1e-9


def test_ladder_run_logs_one_column_per_scale_and_replays(tmp_path, tiny_factory):
    cfg = RunConfig(name="lad", seed=200, rounds=3, lr=1e-2, infer_quant="fp32",
                    step_scales="1,0.5,0.25", out_dir=str(tmp_path))
    d = run(cfg, base_factory=tiny_factory)
    for rec in read_audit(d / "audit.jsonl"):
        assert np.asarray(rec["gains"]).shape == (cfg.n_devices, cfg.n_trainers * 3)
        assert rec["owner"] == [0, 0, 0, 1, 1, 1] and rec["scales"] == [1.0, 0.5, 0.25]
        np.testing.assert_allclose(recompute_w(rec, cfg), rec["w"], atol=1e-6)
        g = np.array([[np.nan if x is None else x for x in row] for row in rec["gains"]])
        assert np.all(g[0, :3] == 0) and np.all(g[1, 3:] == 0)       # own proposal, every scale
        eff = np.array(rec["w"]) * np.array(rec["col_scale"])
        np.testing.assert_allclose(rec["own_weight"][:2], [eff[:3].sum(), eff[3:].sum()], atol=1e-9)


def test_ladder_off_matches_the_original_run(tmp_path, tiny_factory):
    kw = dict(seed=200, rounds=3, lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))
    a = run(RunConfig(name="a", **kw), tiny_factory)
    b = run(RunConfig(name="b", step_scales="1", **kw), tiny_factory)
    load = lambda d: [json.loads(l)["test_loss"] for l in open(d / "metrics.jsonl")]
    assert load(a) == load(b)
    assert "scales" not in read_audit(a / "audit.jsonl")[0]


def test_flower_app_refuses_the_ladder():
    from referee.flower_app.server_app import config_from_run_config
    with pytest.raises(ValueError, match="step-scales"):
        config_from_run_config({"name": "x", "seed": 200, "step-scales": "1,0.5"})


def test_stall_config_names():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "_stall", Path(__file__).resolve().parents[1] / "scripts" / "stall_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.stall_config("referee", 200, 128, "runs").name == "stall/referee_s200_sb128"
    r = mod.stall_config("referee", 200, 128, "runs", "1,0.5,0.25")
    assert r.name == "stall/referee_s200_sb128_ladder1-0.5-0.25" and r.step_scales == "1,0.5,0.25"
    u = mod.stall_config("uniform", 200, 128, "runs", "1,0.5,0.25")
    assert u.name == "stall/uniform_s200_sb128" and u.step_scales == "1"
