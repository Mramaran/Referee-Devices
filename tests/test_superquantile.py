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
