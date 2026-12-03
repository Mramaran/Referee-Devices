import numpy as np
import pytest
import torch

from referee.arms import aggregate
from referee.config import RunConfig
from referee.propose import rescale_to_median
from referee.score import ScoreRow


def test_fedavg_weights_follow_data_size():
    d = [torch.ones(3), 3 * torch.ones(3)]
    upd, r = aggregate("fedavg", d, [60, 40], [None] * 4, np.zeros(4), 2, RunConfig(name="t", seed=0))
    assert torch.allclose(upd, torch.full((3,), 0.6 * 1 + 0.4 * 3))

def test_uniform_uses_rescaled_equal_weights():
    d = [torch.ones(3), 3 * torch.ones(3)]
    upd, r = aggregate("uniform", d, [60, 40], [None] * 4, np.zeros(4), 2, RunConfig(name="t", seed=0))
    assert np.allclose(r.w, [0.5, 0.5]) and torch.allclose(upd, torch.full((3,), 2.0))

def test_trainers_only_ignores_inference_rows():
    # inference-only rows (2,3) say P0 is harmful; trainers-only must not see that
    rows = [ScoreRow(0, np.array([0, 0.0]), np.zeros(2)), ScoreRow(0, np.array([1.0, 0]), np.zeros(2)),
            ScoreRow(0, np.array([-5.0, 0]), np.zeros(2)), ScoreRow(0, np.array([-5.0, 0]), np.zeros(2))]
    d = [torch.ones(3), torch.ones(3)]; cfg = RunConfig(name="t", seed=0)
    _, a = aggregate("referee_trainers_only", d, [1, 1], rows, np.zeros(4), 2, cfg)
    _, b = aggregate("referee", d, [1, 1], rows, np.zeros(4), 2, cfg)
    assert a.w[0] > 0.5 and b.w[0] < 1e-6


# --- extra tests (Review Focus) ---

def test_single_proposal_through_referee():
    d = [torch.tensor([1.0, -2.0, 0.5])]
    rows = [ScoreRow(0, np.array([0.3]), np.array([0.1])), None, ScoreRow(0, np.array([0.2]), np.zeros(1))]
    upd, r = aggregate("referee", d, [5], rows, np.zeros(3), 2, RunConfig(name="t", seed=0))
    assert np.allclose(r.w, [1], atol=1e-6)
    assert upd.dtype == torch.float32 and torch.allclose(upd, d[0], atol=1e-6)
    assert r.used_rows.tolist() == [0, 1, 2] and np.isnan(r.predicted[1])


@pytest.mark.parametrize("arm", ["fedavg", "uniform", "referee", "referee_trainers_only"])
def test_no_proposals_raises(arm):
    with pytest.raises(ValueError):
        aggregate(arm, [], [], [None] * 2, np.zeros(2), 2, RunConfig(name="t", seed=0))


def test_unknown_arm_raises():
    with pytest.raises(ValueError):
        aggregate("median", [torch.ones(2)], [1], [None], np.zeros(1), 1, RunConfig(name="t", seed=0))


def test_all_nan_rows_give_zero_update_with_note():
    nan = np.full(2, np.nan)
    rows = [ScoreRow(0, nan, nan), ScoreRow(0, nan, nan), None]
    d = [torch.ones(3), 2 * torch.ones(3)]
    upd, r = aggregate("referee", d, [1, 1], rows, np.zeros(3), 2, RunConfig(name="t", seed=0))
    assert torch.equal(upd, torch.zeros(3)) and "no referees present" in r.note


def test_referee_update_is_weighted_sum_of_rescaled_deltas():
    d = [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 4.0]), torch.tensor([3.0, 3.0])]
    rows = [ScoreRow(0, np.array([1.0, 0.6, -0.2]), np.zeros(3)),
            ScoreRow(0, np.array([0.1, 0.8, 0.3]), np.zeros(3))]
    upd, r = aggregate("referee", d, [1, 1, 1], rows, np.array([0.0, 0.4]), 2, RunConfig(name="t", seed=0))
    resc = rescale_to_median(d)
    expect = sum(float(w) * x for w, x in zip(r.w, resc))
    assert torch.allclose(upd, expect, atol=1e-6) and r.w.sum() > 0


def test_placeholder_results_for_non_referee_arms():
    d = [torch.ones(3), 3 * torch.ones(3)]
    for arm in ("fedavg", "uniform"):
        _, r = aggregate(arm, d, [60, 40], [None] * 4, np.zeros(4), 2, RunConfig(name="t", seed=0))
        assert r.note == arm and np.isnan(r.objective) and r.used_rows.size == 0
        assert r.predicted.shape == (4,) and np.isnan(r.predicted).all()
    _, r = aggregate("fedavg", d, [60, 40], [None] * 4, np.zeros(4), 2, RunConfig(name="t", seed=0))
    assert r.w.dtype == np.float64 and np.allclose(r.w, [0.6, 0.4])


def test_vote_referee_update_is_weighted_rescaled_deltas():
    d = [torch.ones(3), 3 * torch.ones(3)]
    rows = [ScoreRow(0, np.array([0.0, -1.0]), np.zeros(2)), ScoreRow(0, np.array([1.0, 0.0]), np.zeros(2)),
            ScoreRow(0, np.array([1.0, -1.0]), np.zeros(2)), ScoreRow(0, np.array([1.0, -1.0]), np.zeros(2))]
    upd, r = aggregate("vote_referee", d, [1, 1], rows, np.zeros(4), 2, RunConfig(name="t", seed=0, arm="vote_referee"), owner=[0, 1])
    assert r.w.tolist() == [1.0, 0.0]
    assert torch.allclose(upd, rescale_to_median(d)[0])
