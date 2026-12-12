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

@pytest.mark.parametrize("arm", ["fedavg", "uniform", "referee", "referee_trainers_only",
                                 "superquantile", "superquantile_referee"])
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



def test_run_script_drop_flag(tmp_path):
    mod = _load_script("run")
    cfg = mod.parse_config(["--name", "x", "--seed", "200", "--n-trainers", "4", "--n-infer-only", "4",
                            "--rounds", "15", "--drop", "3:6-9"])
    assert cfg.drop == "3:6-9" and cfg.absent(7) == frozenset({2})

# ---- fixed monitor batch: excess, realised, verify ----

@pytest.mark.parametrize("arm", ["referee", "uniform"])
def test_excess_and_realised_come_from_the_monitor_batch(tmp_path, tiny_factory, arm):
    cfg = RunConfig(name=arm, seed=200, rounds=4, arm=arm, lr=1e-2, infer_quant="fp32",
                    out_dir=str(tmp_path))
    d = run(cfg, base_factory=tiny_factory)
    recs = read_audit(d / "audit.jsonl")
    ref = np.array(recs[0]["monitor_loss"])
    for j, rec in enumerate(recs):
        mon = np.array(rec["monitor_loss"])
        np.testing.assert_allclose(rec["excess"], mon - ref, atol=1e-12)
        assert len(rec["verify"]) == cfg.n_devices and None not in rec["verify"]
        assert len(rec["realised"]) == cfg.n_devices and None not in rec["realised"]
        if j + 1 < len(recs):   # realised of round r = monitor at its start - at round r+1's start
            np.testing.assert_allclose(rec["realised"], mon - np.array(recs[j + 1]["monitor_loss"]),
                                       atol=1e-12)
        own = rec["own_weight"]
        assert rec["owner"] == [0, 1] and own[2:] == [0.0] * 3
        np.testing.assert_allclose(own[:2], rec["w"], atol=1e-12)
        assert "objective" in rec and "used_rows" in rec
    assert recs[0]["excess"] == [0.0] * cfg.n_devices


def test_monitor_batch_is_fixed_and_separate_from_round_rng():
    from referee.engine import draw_round, monitor_idx

    cfg = RunConfig(name="m", seed=200, score_batch=8)
    a, b = monitor_idx(cfg, 3, 50), monitor_idx(cfg, 3, 50)
    assert np.array_equal(a, b) and len(set(a.tolist())) == 8
    assert not np.array_equal(a, monitor_idx(cfg, 4, 50))
    assert len(monitor_idx(cfg, 0, 5)) == 5
    r1, r2 = np.random.default_rng(200), np.random.default_rng(200)
    monitor_idx(cfg, 0, 50)
    x = draw_round(r1, cfg, [50, 60], [100, None])
    y = draw_round(r2, cfg, [50, 60], [100, None])
    assert all(np.array_equal(p, q) for p, q in zip(x[0], y[0]))


def test_reference_is_never_set_from_non_finite():
    from referee.engine import set_reference

    ref = np.full(3, np.nan)
    assert not set_reference(ref, 0, float("inf")) and np.isnan(ref[0])
    assert not set_reference(ref, 1, None)
    assert set_reference(ref, 2, 1.5) and ref[2] == 1.5
    assert not set_reference(ref, 2, 2.5) and ref[2] == 1.5


def test_server_mix_non_finite_monitor_and_sentinel_are_noted(tmp_path):
    import torch

    from referee.audit import AuditLog
    from referee.engine import server_mix
    from referee.score import HARM_SENTINEL, ScoreRow

    cfg = RunConfig(name="x", seed=0)
    rows = [ScoreRow(1.0, np.array([0.1, 0.2]), np.full(2, 0.01), monitor_loss=1.0) for _ in range(4)]
    rows[2] = ScoreRow(1.0, np.array([HARM_SENTINEL, 0.2]), np.array([0.0, 0.01]), monitor_loss=float("inf"))
    audit = AuditLog(tmp_path / "a.jsonl")
    last = np.full(4, np.nan)
    server_mix(1, rows, [torch.ones(3), torch.ones(3)], [0, 1], [5, 5], np.ones(4), cfg, audit,
               torch.zeros(3), last_excess=last)
    rec = read_audit(tmp_path / "a.jsonl")[0]
    assert rec["excess"] == [0.0] * 4 and rec["present"][2] is True and 2 in rec["used_rows"]
    assert "no finite excess for present devices [2]" in rec["note"]
    assert "device 2 proposal 0" in rec["note"]
    assert np.isnan(last[2]) and last[0] == 0.0
    np.testing.assert_allclose(recompute_w(rec, cfg), rec["w"], atol=1e-12)


def test_run_writes_data_info_summary_and_eval_seconds(tmp_path, tiny_factory):
    from referee.engine import build_devices

    cfg = RunConfig(name="w", seed=200, rounds=1, infer_quant="fp32", out_dir=str(tmp_path))
    d = run(cfg, base_factory=tiny_factory)
    info = json.loads((d / "data.json").read_text())
    devs = build_devices(cfg, tiny_factory)
    assert info["split_hashes"] == [x.split_hash for x in devs]
    assert info["token_fingerprints"] == [x.token_fp() for x in devs]
    assert info["dataset"]["source"] == "TinyFactory"
    s = json.loads((d / "run_summary.json").read_text())
    assert s["wall_seconds"] >= s["setup_seconds"] > 0 and s["rounds"] == 1
    m = [json.loads(l) for l in open(d / "metrics.jsonl")]
    assert all(x["eval_seconds"] > 0 for x in m)


def test_evaluate_single_pass_matches_label_loss_and_acc(tiny_factory):
    from referee.engine import _evaluate, _test_batches, build_devices
    import torch

    from referee.model import get_b, label_acc, label_loss

    cfg = RunConfig(name="e", seed=200, infer_quant="fp32")
    devs = build_devices(cfg, tiny_factory)
    tb = _test_batches(devs, cfg, devs[0].pad_token_id)
    model, b = devs[0].model, get_b(devs[0].model)
    calls = []
    h = model.register_forward_hook(lambda *a: calls.append(1))
    try:
        loss, acc = _evaluate(model, b, tb, devs[0].label_ids)
    finally:
        h.remove()
    assert len(calls) == sum(len(x) for x in tb)
    for i, batches in enumerate(tb):
        n = sum(x["label"].shape[0] for x in batches)
        with torch.no_grad():
            ref_l = sum(float(label_loss(model, x, devs[0].label_ids).double().sum()) for x in batches) / n
        ref_a = sum(label_acc(model, x, devs[0].label_ids) * x["label"].shape[0] for x in batches) / n
        assert loss[i] == pytest.approx(ref_l, abs=1e-9) and acc[i] == pytest.approx(ref_a, abs=1e-12)


def test_run_script_refuses_config_with_field_flags_and_resolves_out_dir(tmp_path, capsys):
    mod = _load_script("run")
    p = tmp_path / "c.json"
    RunConfig(name="x", seed=200, score_batch=128).to_json(p)
    with pytest.raises(SystemExit):
        mod.parse_config(["--config", str(p), "--score-batch", "64"])
    assert "cannot be combined" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        mod.parse_config(["--config", str(p), "--score-batch=64"])
    assert mod.parse_config(["--config", str(p), "--allow-reserved-seed"]).score_batch == 128
    assert mod.resolve_out_dir(RunConfig(name="x", seed=200)).out_dir == str(ROOT / "runs")
    assert mod.resolve_out_dir(RunConfig(name="x", seed=200, out_dir=str(tmp_path))).out_dir == str(tmp_path)
    with pytest.raises(SystemExit):
        mod.parse_config(["--name", "x", "--seed", "200", "--arm", "median"])


def test_plot_curves_clear_message_without_metrics(tmp_path):
    mod = _load_script("plot_curves")
    with pytest.raises(SystemExit, match="no config.json"):
        mod.main([str(tmp_path)])
    RunConfig(name="x", seed=200).to_json(tmp_path / "config.json")
    (tmp_path / "metrics.jsonl").write_text("")
    with pytest.raises(SystemExit, match="no rows"):
        mod.main([str(tmp_path)])


def test_peak_mem_uses_dev_seed():
    from referee.seeds import DEV, is_reserved

    pm = _load_script("peak_mem")
    assert pm.DEV_SEED in DEV and not is_reserved(pm.DEV_SEED)


def test_monitor_batch_differs_from_round_one_scoring_batch():
    # The monitor stream must be domain-separated from default_rng(cfg.seed): numpy pads
    # seed entropy with zero words, so default_rng([seed, 0]) would equal default_rng(seed)
    # and device 0's monitor batch would be its round-1 scoring batch.
    from referee.engine import draw_round, monitor_idx

    n_val = [50, 60, 70, 40, 55]
    for seed in (0, 1, 7, 100, 200, 201):
        cfg = RunConfig(name="m", seed=seed, score_batch=8)
        val_idx, _ = draw_round(np.random.default_rng(seed), cfg, n_val,
                                [100, 100, None, None, None])
        for i, n in enumerate(n_val):
            mon = monitor_idx(cfg, i, n)
            assert len(mon) == 8
            assert not np.array_equal(np.sort(mon), np.sort(val_idx[i])), (seed, i)


def test_run_script_rejects_abbreviated_flags_with_config(tmp_path, capsys):
    # an abbreviation (--score-b) would bypass the --config conflict check
    mod = _load_script("run")
    assert mod._parser().allow_abbrev is False
    p = tmp_path / "c.json"
    RunConfig(name="x", seed=200, score_batch=128).to_json(p)
    with pytest.raises(SystemExit):
        mod.parse_config(["--config", str(p), "--score-b", "64"])
    assert "unrecognized arguments" in capsys.readouterr().err


def test_vote_referee_tiny_run(tmp_path, tiny_factory):
    cfg = RunConfig(name="v", seed=100, rounds=3, arm="vote_referee", n_trainers=4, n_infer_only=4,
                    lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))
    d = run(cfg, tiny_factory)
    assert all(np.isfinite(json.loads(l)["test_loss"]).all() for l in open(d / "metrics.jsonl"))
    for rec in read_audit(d / "audit.jsonl"):
        assert abs(sum(rec["w"]) - 1) < 1e-12 and not rec["no_update"]
        assert {"votes_yes", "voters", "accepted", "forced"} <= set(rec)
        assert np.allclose(recompute_w(rec, cfg), rec["w"])


def test_fedmgda_tiny_run(tmp_path, tiny_factory):
    cfg = RunConfig(name="m", seed=100, rounds=3, arm="fedmgda", n_trainers=4, n_infer_only=4,
                    lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))
    d = run(cfg, tiny_factory)
    assert all(np.isfinite(json.loads(l)["test_loss"]).all() for l in open(d / "metrics.jsonl"))
    for rec in read_audit(d / "audit.jsonl"):
        assert abs(sum(rec["w"]) - 1) < 1e-12 and not rec["no_update"]
        assert {"gram", "update_norm", "median_norm"} <= set(rec)
        assert np.allclose(recompute_w(rec, cfg), rec["w"])



def test_fedprox_tiny_run_differs_from_fedavg(tmp_path, tiny_factory):
    kw = dict(seed=100, rounds=3, n_trainers=4, n_infer_only=4, lr=1e-2, infer_quant="fp32", out_dir=str(tmp_path))
    a = run(RunConfig(name="a", arm="fedavg", **kw), tiny_factory)
    p = run(RunConfig(name="p", arm="fedprox", mu=10.0, **kw), tiny_factory)
    load = lambda d: [json.loads(l)["test_loss"] for l in open(d / "metrics.jsonl")]
    assert load(a)[0] == load(p)[0] and load(a)[-1] != load(p)[-1]
    recs = read_audit(p / "audit.jsonl")
    assert all(r["mu"] == 10.0 and abs(sum(r["w"]) - 1) < 1e-12 for r in recs)
    assert [r["w"] for r in recs] == [r["w"] for r in read_audit(a / "audit.jsonl")]


def test_b_with_small_scoring_batch_runs(tmp_path, tiny_factory):
    cfg = RunConfig(name="sb", seed=100, rounds=3, arm="superquantile_referee", n_trainers=4, n_infer_only=4,
                    lr=1e-2, score_batch=8, infer_quant="fp32", out_dir=str(tmp_path))
    d = run(cfg, tiny_factory)
    for rec in read_audit(d / "audit.jsonl"):
        assert abs(sum(rec["w"]) - 1) < 1e-9 and np.allclose(recompute_w(rec, cfg), rec["w"])


# ---- scripted outage (--drop) in the round ----

def _cfg(tmp_path, **kw):
    return RunConfig(name=kw.pop("name", "d"), seed=100, rounds=5, n_trainers=2, n_infer_only=2,
                     infer_quant="fp32", out_dir=str(tmp_path), **kw)


def test_absent_trainer_does_not_propose_or_score(tmp_path, tiny_factory):
    d = run(_cfg(tmp_path, arm="superquantile_referee", drop="2:3-4"), tiny_factory)
    for rec in read_audit(d / "audit.jsonl"):
        off = rec["round"] in (3, 4)
        assert (1 not in rec["owner"]) == off
        assert rec["present"] == [True, not off, True, True]
    assert json.loads((d / "config.json").read_text())["drop"] == "2:3-4"


def test_absent_referee_row_is_none_and_run_continues(tmp_path, tiny_factory):
    d = run(_cfg(tmp_path, arm="referee", drop="4:2-3"), tiny_factory)
    assert [r["present"][3] for r in read_audit(d / "audit.jsonl")] == [True, False, False, True, True]
    assert len(open(d / "metrics.jsonl").read().splitlines()) == 6


def test_outage_leaves_round_draws_and_earlier_rounds_unchanged(tmp_path, tiny_factory, monkeypatch):
    import referee.engine as eng
    seen, real = {}, eng.draw_round

    def spy(rng, cfg, n_val, n_train):
        out = real(rng, cfg, n_val, n_train)
        seen.setdefault(cfg.name, []).append([v.tolist() for v in out[0]])
        return out
    monkeypatch.setattr(eng, "draw_round", spy)
    a = run(_cfg(tmp_path, name="a", arm="fedavg"), tiny_factory)
    b = run(_cfg(tmp_path, name="b", arm="fedavg", drop="2:4-5"), tiny_factory)
    assert seen["a"] == seen["b"]
    load = lambda d: [json.loads(l)["test_loss"] for l in open(d / "metrics.jsonl")]
    assert load(a)[:4] == load(b)[:4] and load(a)[4] != load(b)[4]
