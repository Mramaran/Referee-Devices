import numpy as np
import pytest
import torch

from referee.arms import aggregate
from referee.config import ARMS, RunConfig
from referee.mix import superquantile_weights
from referee.score import ScoreRow


def test_worst_trainer_gets_tail_plus_even_share():
    w, note = superquantile_weights([0.2, 0.9, 0.5, 0.4])
    np.testing.assert_allclose(w, [0.125, 0.625, 0.125, 0.125])
    assert note == ""

@pytest.mark.parametrize("losses,tail,expected", [
    ([1.0, 2.0], 0.25, [0.25, 0.75]),
    ([3.0, 2.0, 1.0], 0.5, [(2/3 + 1/3) / 2, (1/3 + 1/3) / 2, (0 + 1/3) / 2]),
    ([1, 2, 3, 4, 5, 6, 7, 8], 0.25, [0.0625] * 6 + [0.3125] * 2),
    ([0.7], 0.25, [1.0]),
])
def test_tail_is_taken_by_equal_mass_with_a_fractional_boundary(losses, tail, expected):
    w, _ = superquantile_weights(losses, tail_frac=tail)
    np.testing.assert_allclose(w, expected)
    assert abs(w.sum() - 1) < 1e-12

def test_equal_losses_rank_by_proposal_index():
    w, _ = superquantile_weights([0.5, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(w, [0.625, 0.125, 0.125, 0.125])

def test_unknown_loss_keeps_even_share_only():
    w, note = superquantile_weights([np.nan, 0.9, None, 0.4])
    np.testing.assert_allclose(w, [0.125, 0.625, 0.125, 0.125])
    w, note = superquantile_weights([np.nan, None])
    np.testing.assert_allclose(w, [0.5, 0.5])
    assert "even weights" in note

def _row(monitor, k=2):
    return ScoreRow(0.0, np.zeros(k), np.zeros(k), monitor_loss=monitor)

def test_arm_uses_each_proposers_own_monitor_loss():
    assert "superquantile" in ARMS
    cfg = RunConfig(name="t", seed=200, arm="superquantile", n_trainers=2, n_infer_only=2)
    # proposals come from devices 1 and 0 (owner order), device 1 is worse off;
    # the inference-only rows (2, 3) have the highest loss and must be ignored
    rows = [_row(0.3), _row(0.8), _row(9.0), _row(9.0)]
    d = [torch.ones(3), 3 * torch.ones(3)]
    upd, r = aggregate("superquantile", d, [1, 1], rows, np.zeros(4), 2, cfg, owner=[1, 0])
    np.testing.assert_allclose(r.w, [0.75, 0.25])
    assert torch.allclose(upd, torch.full((3,), 2.0))        # both rescaled to norm of median
    assert r.note.startswith("superquantile")

def test_arm_with_absent_proposer_row_and_single_proposal():
    cfg = RunConfig(name="t", seed=200, arm="superquantile", n_trainers=2, n_infer_only=2)
    d = [torch.ones(3), torch.ones(3)]
    _, r = aggregate("superquantile", d, [1, 1], [None, _row(0.8), None, None], np.zeros(4), 2, cfg,
                     owner=[0, 1])
    np.testing.assert_allclose(r.w, [0.25, 0.75])
    _, r = aggregate("superquantile", d[:1], [1], [_row(0.8, 1)] * 4, np.zeros(4), 2, cfg, owner=[0])
    np.testing.assert_allclose(r.w, [1.0])


from referee.audit import leave_one_out
from referee.config import LP_ARMS, full_step
from referee.mix import solve_mix


def test_full_step_picks_the_least_harmful_mix_instead_of_no_update():
    # every proposal hurts the worst-off device (row 3); P1 hurts it least
    gains = np.array([[0.2, 0.1], [0.2, 0.1], [0.2, 0.1], [-0.5, -0.1]])
    se = np.zeros((4, 2)); excess = np.array([0.0, 0.0, 0.0, 1.0])
    assert solve_mix(excess, gains, se).w.sum() < 1e-9
    r = solve_mix(excess, gains, se, full_step=True)
    assert abs(r.w.sum() - 1) < 1e-9 and r.w[1] > 0.99

def test_full_step_equals_referee_when_referee_already_uses_the_full_step():
    gains = np.array([[0.3, 0.1], [0.2, 0.4], [0.3, 0.2]])
    se = np.zeros((3, 2)); excess = np.zeros(3)
    a = solve_mix(excess, gains, se)
    assert abs(a.w.sum() - 1) < 1e-9
    np.testing.assert_allclose(solve_mix(excess, gains, se, full_step=True).w, a.w, atol=1e-7)

def test_full_step_with_no_referee_present_uses_even_weights():
    r = solve_mix(np.zeros(3), np.zeros((3, 2)), np.zeros((3, 2)), present=np.zeros(3, bool),
                  full_step=True)
    np.testing.assert_allclose(r.w, [0.5, 0.5])
    assert "even weights" in r.note
    # the plain referee program keeps its zero update
    assert solve_mix(np.zeros(3), np.zeros((3, 2)), np.zeros((3, 2)),
                     present=np.zeros(3, bool)).w.sum() == 0

def test_arm_superquantile_referee_reads_every_device_row():
    assert "superquantile_referee" in ARMS and "superquantile_referee" in LP_ARMS
    assert full_step("superquantile_referee") and not full_step("referee")
    cfg = RunConfig(name="t", seed=200, arm="superquantile_referee", n_trainers=2, n_infer_only=2)
    rows = [ScoreRow(0, np.array([0.0, 0.1]), np.zeros(2)), ScoreRow(0, np.array([0.1, 0.0]), np.zeros(2)),
            ScoreRow(0, np.array([-0.5, -0.1]), np.zeros(2)), ScoreRow(0, np.array([-0.5, -0.1]), np.zeros(2))]
    d = [torch.ones(3), torch.ones(3)]
    upd, r = aggregate("superquantile_referee", d, [1, 1], rows, np.array([0, 0, 1.0, 1.0]), 2, cfg,
                       owner=[0, 1])
    assert abs(r.w.sum() - 1) < 1e-9 and r.w[1] > 0.99
    assert torch.allclose(upd, torch.ones(3), atol=1e-6)
    _, one = aggregate("superquantile_referee", d[:1], [1],
                       [ScoreRow(0, np.array([-1.0]), np.zeros(1))] * 4, np.zeros(4), 2, cfg, owner=[0])
    np.testing.assert_allclose(one.w, [1.0], atol=1e-9)

def test_leave_one_out_uses_the_full_step_for_this_arm():
    cfg = RunConfig(name="t", seed=200, arm="superquantile_referee", n_trainers=2, n_infer_only=2)
    gains = np.array([[0.2, 0.1], [0.2, 0.1], [0.2, 0.1], [-0.5, -0.1]])
    loo = leave_one_out(np.array([0, 0, 0, 1.0]), gains, np.zeros((4, 2)), cfg)
    assert loo[3] > 0.5          # without device 3 the mix moves to P0


from referee.audit import read_audit, recompute_w
from referee.engine import run


@pytest.mark.parametrize("arm", ["superquantile", "superquantile_referee"])
def test_run_applies_an_update_every_round_and_replays(tmp_path, tiny_factory, arm):
    cfg = RunConfig(name=arm, seed=200, rounds=4, arm=arm, lr=1e-2, infer_quant="fp32",
                    out_dir=str(tmp_path))
    recs = read_audit(run(cfg, base_factory=tiny_factory) / "audit.jsonl")
    assert len(recs) == 4
    for rec in recs:
        assert rec["no_update"] is False
        assert abs(sum(rec["w"]) - 1) < 1e-6
        np.testing.assert_allclose(recompute_w(rec, cfg), rec["w"], atol=1e-6)
        assert np.asarray(rec["gains"]).shape == (cfg.n_devices, cfg.n_trainers)

def test_replay_still_refuses_arms_without_a_rule():
    with pytest.raises(ValueError):
        recompute_w({"excess": [0.0], "gains": [[0.0]], "se": [[0.0]]},
                    RunConfig(name="t", seed=200, arm="uniform"))
