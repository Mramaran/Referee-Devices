import json

import numpy as np
import pytest

from referee.audit import AuditLog, leave_one_out, read_audit, recompute_w
from referee.config import RunConfig
from referee.mix import solve_mix


def test_replay_reproduces_logged_weights(tmp_path):
    rng = np.random.default_rng(1); cfg = RunConfig(name="t", seed=0)
    e, g, s = rng.normal(size=8), rng.normal(size=(8, 4)), rng.random((8, 4)) * 0.1
    m = solve_mix(e, g, s); log = AuditLog(tmp_path / "a.jsonl")
    log.write(0, m, e, g, s, leave_one_out(e, g, s, cfg), [1.0] * 4)
    rec = read_audit(tmp_path / "a.jsonl")[0]
    assert np.allclose(recompute_w(rec, cfg), m.w, atol=1e-6)

def test_leave_one_out_flags_the_decisive_referee():
    g = np.array([[2.0, 1.0], [2.0, 1.0], [-3.0, 1.0]])   # P0 is best for 0 and 1; only device 2 objects
    loo = leave_one_out(np.zeros(3), g, np.zeros((3, 2)), RunConfig(name="t", seed=0))
    assert loo.argmax() == 2


def _table(seed=1, n=8, k=4):
    rng = np.random.default_rng(seed)
    return rng.normal(size=n), rng.normal(size=(n, k)), rng.random((n, k)) * 0.1

def test_loo_hand_checked_and_absent_is_zero():
    g = np.array([[2.0, 1.0], [2.0, 1.0], [-3.0, 1.0]])
    cfg = RunConfig(name="t", seed=0)
    assert np.allclose(leave_one_out(np.zeros(3), g, np.zeros((3, 2)), cfg), [0, 0, 2], atol=1e-6)
    loo = leave_one_out(np.zeros(3), g, np.zeros((3, 2)), cfg, present=np.array([True, True, False]))
    assert loo[2] == 0.0

def test_replay_with_absent_and_nan_rows(tmp_path):
    cfg = RunConfig(name="t", seed=0)
    e, g, s = _table()
    present = np.ones(8, bool); present[2] = False
    g[5, 1] = np.nan
    m = solve_mix(e, g, s, present=present)
    log = AuditLog(tmp_path / "a.jsonl")
    log.write(3, m, e, g, s, leave_one_out(e, g, s, cfg, present), [1.0] * 4, present=present)
    text = (tmp_path / "a.jsonl").read_text()
    assert "NaN" not in text and "Infinity" not in text
    def boom(c):
        raise ValueError(c)
    json.loads(text.splitlines()[0], parse_constant=boom)
    rec = read_audit(tmp_path / "a.jsonl")[0]
    assert rec["present"][2] is False
    assert np.allclose(recompute_w(rec, cfg), m.w, atol=1e-6)

def test_share_and_no_update_for_zero_w(tmp_path):
    e, g, s = np.zeros(3), -np.ones((3, 2)), np.zeros((3, 2))
    m = solve_mix(e, g, s)
    log = AuditLog(tmp_path / "sub" / "dir" / "a.jsonl")
    log.write(0, m, e, g, s, np.zeros(3), [1.0, 1.0])
    rec = read_audit(tmp_path / "sub" / "dir" / "a.jsonl")[0]
    assert rec["no_update"] is True and rec["share"] == [0.0, 0.0]
    assert rec["present"] == [True] * 3

def test_share_normalised(tmp_path):
    g = np.array([[1.0, 0.0]] * 4)
    m = solve_mix(np.zeros(4), g, np.zeros((4, 2)))
    log = AuditLog(tmp_path / "a.jsonl")
    log.write(0, m, np.zeros(4), g, np.zeros((4, 2)), np.zeros(4), [1.0, 1.0])
    rec = read_audit(tmp_path / "a.jsonl")[0]
    assert rec["no_update"] is False and abs(sum(rec["share"]) - 1) < 1e-9

def test_set_realised_merges_into_right_round_sorted(tmp_path):
    p = tmp_path / "a.jsonl"
    e, g, s = _table()
    log = AuditLog(p)
    for r in (1, 0):
        log.write(r, solve_mix(e, g, s), e, g, s, np.zeros(8), [1.0] * 4)
    log.set_realised(1, [0.1, float("nan")])
    recs = read_audit(p)
    assert [r["round"] for r in recs] == [0, 1]
    assert "realised" not in recs[0]
    assert recs[1]["realised"] == [0.1, None]

def test_recompute_trainers_only_slices(tmp_path):
    cfg = RunConfig(name="t", seed=0, arm="referee_trainers_only", n_trainers=3)
    e, g, s = _table()
    m = solve_mix(e[:3], g[:3], s[:3])
    log = AuditLog(tmp_path / "a.jsonl")
    log.write(0, m, e, g, s, np.zeros(8), [1.0] * 4)
    rec = read_audit(tmp_path / "a.jsonl")[0]
    assert np.allclose(recompute_w(rec, cfg), m.w, atol=1e-6)

def test_recompute_rejects_other_arms():
    with pytest.raises(ValueError):
        recompute_w({}, RunConfig(name="t", seed=0, arm="fedavg"))


OLD_ARM_KEYS = {"round", "w", "share", "no_update", "excess", "gains", "se", "predicted", "loo", "note",
                "proposer_norms", "present", "objective", "used_rows", "owner", "own_weight",
                "monitor_loss", "realised", "verify"}

@pytest.mark.parametrize("arm", ["fedavg", "uniform", "referee", "referee_trainers_only",
                                 "superquantile", "superquantile_referee"])
def test_old_arms_audit_keys_unchanged(tmp_path, tiny_factory, arm):
    from referee.engine import run
    cfg = RunConfig(name=arm, seed=100, rounds=2, arm=arm, infer_quant="fp32", out_dir=str(tmp_path))
    recs = read_audit(run(cfg, tiny_factory) / "audit.jsonl")
    assert len(recs) == 2
    for rec in recs:
        assert set(rec) == OLD_ARM_KEYS

def test_write_passes_extra_keys_and_replays_vote(tmp_path):
    from referee.mix import vote_weights
    cfg = RunConfig(name="t", seed=0, arm="vote_referee")
    rng = np.random.default_rng(3)
    g, s = rng.normal(size=(8, 4)), rng.random((8, 4)) * 0.1
    g[5, 2] = np.nan
    present = np.ones(8, bool); present[6] = False
    owner = [0, 1, 2, 3]
    m = vote_weights(g, s, cfg.se_cut, present, owner)
    log = AuditLog(tmp_path / "a.jsonl")
    log.write(1, m, np.zeros(8), g, s, np.zeros(8), [1.0] * 4, present=present.tolist(),
              owner=owner, **m.extra)
    rec = read_audit(tmp_path / "a.jsonl")[0]
    assert rec["votes_yes"] == m.extra["votes_yes"] and rec["forced"] == m.extra["forced"]
    assert np.allclose(recompute_w(rec, cfg), m.w)
