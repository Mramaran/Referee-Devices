import numpy as np

from referee.metrics import bootstrap_ci, paired_wins, worst_device_loss


def test_worst_device_loss_last_three_rounds():
    x = np.array([[9, 9], [1, 2], [1, 4], [1, 3]])
    assert worst_device_loss(x, 3) == 3.0

def test_paired_wins_strict():
    assert paired_wins(np.array([1, 2, 3.0]), np.array([2, 2, 4.0])) == 2

def test_bootstrap_ci_excludes_zero_for_clear_effect():
    lo, hi = bootstrap_ci(np.full(10, -0.5) + np.random.default_rng(0).normal(0, 0.05, 10))
    assert hi < 0
