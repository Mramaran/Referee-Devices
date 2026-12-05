import math

import torch

from referee.model import get_b, label_loss, set_b
from referee.propose import rescale_to_median, train_proposal


def test_training_reduces_loss(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone(); batch = make_batch(16, 0)
    before = label_loss(tiny_model, batch, label_ids).mean()
    d = train_proposal(tiny_model, b0, [batch] * 30, steps=30, lr=1e-2, label_ids=label_ids)
    assert torch.equal(get_b(tiny_model), b0)          # model restored
    set_b(tiny_model, b0 + d)
    assert label_loss(tiny_model, batch, label_ids).mean() < before

def test_rescale_equalises_norms():
    ds = [torch.ones(10), 5 * torch.ones(10), 9 * torch.ones(10)]
    out = rescale_to_median(ds)
    assert all(torch.isclose(o.norm(), ds[1].norm()) for o in out)

def test_rescale_single_proposal_unchanged():
    d = torch.arange(4.0); assert torch.equal(rescale_to_median([d])[0], d)

def test_rescale_zero_norm_stays_zero():
    out = rescale_to_median([torch.zeros(4), torch.ones(4)])
    assert torch.equal(out[0], torch.zeros(4)) and torch.isfinite(out[1]).all()


def test_rescale_even_count_uses_mean_of_middle():
    ds = [torch.ones(3), 3 * torch.ones(3)]
    out = rescale_to_median(ds)
    for o in out:
        assert math.isclose(o.norm().item(), 2 * math.sqrt(3), rel_tol=1e-6)

def test_rescale_does_not_mutate_inputs():
    ds = [torch.ones(4), 5 * torch.ones(4), torch.zeros(4)]
    orig = [d.clone() for d in ds]
    out = rescale_to_median(ds)
    assert all(torch.equal(a, b) for a, b in zip(ds, orig))
    assert all(o is not d for o, d in zip(out, ds))

def test_rescale_empty_and_all_zero():
    assert rescale_to_median([]) == []
    out = rescale_to_median([torch.zeros(3), torch.zeros(3)])
    assert all(torch.equal(o, torch.zeros(3)) for o in out)

def test_rescale_single_zero_delta():
    d = torch.zeros(4)
    out = rescale_to_median([d])
    assert torch.equal(out[0], d) and out[0] is not d

def test_no_grads_left_and_b_global_untouched(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone(); ref = b0.clone()
    train_proposal(tiny_model, b0, [make_batch(8, 1)] * 3, steps=3, lr=1e-2, label_ids=label_ids)
    assert torch.equal(b0, ref)
    assert all(p.grad is None for p in tiny_model.parameters())

def test_steps_zero_gives_zero_delta(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone()
    d = train_proposal(tiny_model, b0, [make_batch(8, 1)], steps=0, lr=1e-2, label_ids=label_ids)
    assert torch.equal(d, torch.zeros_like(b0))

def test_short_iterable_stops_early(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model).clone()
    d = train_proposal(tiny_model, b0, [make_batch(8, 1)], steps=10, lr=1e-2, label_ids=label_ids)
    assert d.norm() > 0


def test_restores_b_on_exception(tiny_model, make_batch, label_ids):
    import pytest

    b0 = get_b(tiny_model).clone()

    def batches():
        yield make_batch(8, 1)
        raise RuntimeError("batch source failed")

    with pytest.raises(RuntimeError, match="batch source failed"):
        train_proposal(tiny_model, b0, batches(), steps=5, lr=1e-2, label_ids=label_ids)
    assert torch.equal(get_b(tiny_model), b0)
    assert all(p.grad is None for p in tiny_model.parameters())


def test_mu_zero_is_bit_identical(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model)
    batches = [make_batch(8, s) for s in range(5)]
    a = train_proposal(tiny_model, b0, batches, 5, 1e-2, label_ids)
    b = train_proposal(tiny_model, b0, batches, 5, 1e-2, label_ids, mu=0.0)
    assert torch.equal(a, b)


def test_mu_shortens_the_delta(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model)
    batches = [make_batch(8, s) for s in range(5)]
    norm = lambda mu: train_proposal(tiny_model, b0, batches, 5, 1e-2, label_ids, mu=mu).norm().item()
    assert norm(10.0) < norm(1.0) < norm(0.0)
    assert norm(10.0) < 0.5 * norm(0.0)


def test_mu_leaves_model_at_b_global_without_grads(tiny_model, make_batch, label_ids):
    b0 = get_b(tiny_model)
    train_proposal(tiny_model, b0, [make_batch(8, 0)], 1, 1e-2, label_ids, mu=1.0)
    assert torch.equal(get_b(tiny_model), b0)
    assert all(p.grad is None for p in tiny_model.parameters())
