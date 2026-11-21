import pytest
import torch

import referee.model as model_mod
from referee.model import build_model, get_b, label_acc, label_loss, set_b


def test_only_lora_b_trains(tiny_model):
    names = [n for n, p in tiny_model.named_parameters() if p.requires_grad]
    assert names and all("lora_B" in n for n in names)


def test_b_roundtrip(tiny_model):
    v = torch.randn_like(get_b(tiny_model)); set_b(tiny_model, v)
    assert torch.equal(get_b(tiny_model), v)


def test_shared_a_init(tiny_base_factory):
    a = build_model(base=tiny_base_factory(), a_seed=0); b = build_model(base=tiny_base_factory(), a_seed=0)
    pa = {n: p for n, p in a.named_parameters() if "lora_A" in n}
    pb = {n: p for n, p in b.named_parameters() if "lora_A" in n}
    assert all(torch.equal(pa[n], pb[n]) for n in pa)


def test_label_loss_shape_and_finite(tiny_model, make_batch, label_ids):
    loss = label_loss(tiny_model, make_batch(8, 0), label_ids)
    assert loss.shape == (8,) and torch.isfinite(loss).all()


def test_changing_b_changes_the_loss(tiny_model, make_batch, label_ids):
    set_b(tiny_model, torch.zeros_like(get_b(tiny_model)))
    l0 = label_loss(tiny_model, make_batch(8, 0), label_ids)
    set_b(tiny_model, torch.ones_like(get_b(tiny_model)))
    l1 = label_loss(tiny_model, make_batch(8, 0), label_ids)
    assert not torch.allclose(l0, l1)


def test_a_init_independent_of_global_rng(tiny_base_factory):
    a = build_model(base=tiny_base_factory(), a_seed=3)
    torch.manual_seed(999)
    b = build_model(base=tiny_base_factory(), a_seed=3)
    c = build_model(base=tiny_base_factory(), a_seed=4)
    pa = {n: p for n, p in a.named_parameters() if "lora_A" in n}
    pb = {n: p for n, p in b.named_parameters() if "lora_A" in n}
    pc = {n: p for n, p in c.named_parameters() if "lora_A" in n}
    assert all(torch.equal(pa[n], pb[n]) for n in pa)
    assert any(not torch.equal(pa[n], pc[n]) for n in pa)


def test_b_starts_at_zero(tiny_model):
    assert torch.count_nonzero(get_b(tiny_model)) == 0


def test_set_b_length_mismatch_raises(tiny_model):
    n = get_b(tiny_model).numel()
    with pytest.raises(ValueError):
        set_b(tiny_model, torch.zeros(n + 1))


def test_label_loss_uses_last_non_pad_position(tiny_model, make_batch, label_ids):
    set_b(tiny_model, torch.randn_like(get_b(tiny_model)))
    batch = make_batch(4, 1)
    short = {"input_ids": batch["input_ids"][:, :10].clone(),
             "attention_mask": torch.ones(4, 10, dtype=torch.long)}
    ref = label_loss(tiny_model, {**short, "label": batch["label"]}, label_ids)
    padded_ids = torch.cat([short["input_ids"], torch.zeros(4, 6, dtype=torch.long)], 1)
    mask = torch.cat([torch.ones(4, 10, dtype=torch.long), torch.zeros(4, 6, dtype=torch.long)], 1)
    got = label_loss(tiny_model, {"input_ids": padded_ids, "attention_mask": mask,
                                  "label": batch["label"], "extra": "ignored"}, label_ids)
    assert torch.allclose(ref, got, atol=1e-5)


def test_label_acc_in_unit_interval(tiny_model, make_batch, label_ids):
    acc = label_acc(tiny_model, make_batch(8, 0), label_ids)
    assert isinstance(acc, float) and 0.0 <= acc <= 1.0


def test_quantised_without_cuda_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        model_mod.build_model(quant="4bit")
    with pytest.raises(RuntimeError, match="CUDA"):
        model_mod.build_model(quant="8bit")


def test_label_logits_match_full_logits_on_right_padded_batch(tiny_model, label_ids):
    import torch

    from referee.model import _label_logits, label_loss, set_b, get_b
    import torch.nn.functional as F

    g = torch.Generator().manual_seed(5)
    ids = torch.randint(4, 100, (6, 12), generator=g)
    mask = torch.ones(6, 12, dtype=torch.long)
    for j, n in enumerate([12, 9, 5, 12, 1, 7]):   # right padding
        mask[j, n:] = 0
        ids[j, n:] = 1
    batch = {"input_ids": ids, "attention_mask": mask, "label": torch.tensor([0, 1, 2, 3, 0, 1])}
    set_b(tiny_model, torch.randn(get_b(tiny_model).numel(), generator=g) * 0.1)
    with torch.no_grad():
        full = tiny_model(input_ids=ids, attention_mask=mask).logits
        ref = full[torch.arange(6), mask.sum(-1) - 1][:, label_ids].float()
        new = _label_logits(tiny_model, batch, label_ids)
        torch.testing.assert_close(new, ref, atol=1e-5, rtol=0)
        torch.testing.assert_close(label_loss(tiny_model, batch, label_ids),
                                   F.cross_entropy(ref, batch["label"], reduction="none"),
                                   atol=1e-5, rtol=0)
