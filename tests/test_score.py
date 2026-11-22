import numpy as np
import torch

from referee.model import get_b
from referee.propose import train_proposal
from referee.score import ScoreRow, score_proposals


def test_helpful_proposal_scores_positive(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone(); batch = make_batch(32, 0)
    # lr 1e-3 keeps the proposal small enough that its negation hurts (at 1e-2, -good also lowered the loss)
    good = train_proposal(tiny_model, b0, [batch] * 30, 30, 1e-3, label_ids)
    row = score_proposals(tiny_model, b0, [good, -good], batch, label_ids)
    assert row.gains[0] > 0 > row.gains[1] and (row.se > 0).all()


def test_own_proposal_is_zero(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone(); d = torch.randn_like(b0) * 0.1
    row = score_proposals(tiny_model, b0, [d, d], make_batch(8, 0), label_ids, own_idx=0)
    assert row.gains[0] == 0 and row.se[0] == 0 and row.gains[1] != 0


def test_no_gradients_and_model_restored(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone()
    score_proposals(tiny_model, b0, [torch.randn_like(b0)], make_batch(8, 0), label_ids)
    assert torch.equal(get_b(tiny_model), b0)
    assert all(p.grad is None for p in tiny_model.parameters())


def test_forward_pass_count(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone()
    ds = [torch.randn_like(b0) * 0.1 for _ in range(3)]
    calls = []
    h = tiny_model.register_forward_hook(lambda *a: calls.append(1))
    try:
        score_proposals(tiny_model, b0, ds, make_batch(8, 0), label_ids)
        assert len(calls) == 4
        calls.clear()
        score_proposals(tiny_model, b0, ds, make_batch(8, 0), label_ids, own_idx=1)
        assert len(calls) == 3
    finally:
        h.remove()


def test_zero_delta_gain_exactly_zero(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone()
    row = score_proposals(tiny_model, b0, [torch.zeros_like(b0)], make_batch(8, 0), label_ids)
    assert row.gains[0] == 0 and row.se[0] == 0


def test_empty_deltas(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone()
    row = score_proposals(tiny_model, b0, [], make_batch(8, 0), label_ids)
    assert row.gains.shape == (0,) and row.se.shape == (0,)
    assert np.isfinite(row.base_loss)


def test_inputs_not_mutated_and_dtype(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone(); d = torch.randn_like(b0) * 0.1
    b0c, dc = b0.clone(), d.clone()
    row = score_proposals(tiny_model, b0, [d], make_batch(8, 0), label_ids)
    assert torch.equal(b0, b0c) and torch.equal(d, dc)
    assert row.gains.dtype == np.float64 and row.se.dtype == np.float64


def test_single_example_se_is_nan(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone()
    row = score_proposals(tiny_model, b0, [torch.randn_like(b0)], make_batch(1, 0), label_ids)
    assert np.isnan(row.se[0])


def test_restores_on_error(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone()
    try:
        score_proposals(tiny_model, b0, [torch.randn_like(b0), torch.zeros(3)],
                        make_batch(8, 0), label_ids)
    except Exception:
        pass
    assert torch.equal(get_b(tiny_model), b0)


def test_scorerow_positional():
    r = ScoreRow(0, np.array([0, 0.0]), np.zeros(2))
    assert r.gains.shape == (2,)


def test_non_finite_proposal_loss_gets_sentinel_gain(tiny_model, make_batch, label_ids):
    from referee.score import HARM_SENTINEL

    b0 = get_b(tiny_model).clone()
    bad = torch.full_like(b0, float("inf"))
    row = score_proposals(tiny_model, b0, [bad, torch.randn_like(b0) * 0.01],
                          make_batch(8, 0), label_ids)
    assert row.gains[0] == HARM_SENTINEL and row.se[0] == 0
    assert np.isfinite(row.gains[1]) and np.isfinite(row.se[1]) and np.isfinite(row.base_loss)
    assert torch.equal(get_b(tiny_model), b0)
    assert np.isnan(row.monitor_loss)          # only the engine's device_score fills it
