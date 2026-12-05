"""Local proposal training and median-norm rescaling."""
from __future__ import annotations

from itertools import islice
from typing import Iterable

import numpy as np
import torch

from referee.model import get_b, label_loss, set_b


def train_proposal(model, b_global: torch.Tensor, batches: Iterable[dict], steps: int,
                   lr: float, label_ids: list[int], mu: float = 0.0) -> torch.Tensor:
    """Run ``steps`` AdamW steps on lora_B from ``b_global``; return the delta.

    With ``mu > 0`` each step's loss adds the FedProx term
    ``0.5 * mu * ||lora_B - b_global||^2``; with ``mu == 0`` the term is skipped
    entirely. The model is left at ``b_global`` with no gradients stored.
    """
    b_start = b_global.detach().clone()
    params = [p for n, p in model.named_parameters() if "lora_B" in n and p.requires_grad]
    try:
        set_b(model, b_start)
        model.eval()
        opt = torch.optim.AdamW(params, lr=lr)
        anchors = [p.detach().clone() for p in params] if mu > 0 else None
        for batch in islice(batches, max(int(steps), 0)):
            opt.zero_grad(set_to_none=True)
            loss = label_loss(model, batch, label_ids).mean()
            if mu > 0:
                loss = loss + 0.5 * mu * sum(((p - p0) ** 2).sum()
                                             for p, p0 in zip(params, anchors))
            loss.backward()
            opt.step()
        delta = get_b(model) - b_start.float().cpu()
    finally:
        set_b(model, b_start)
        model.zero_grad(set_to_none=True)
    return delta


def median_norm(deltas: list[torch.Tensor]) -> float:
    """The target norm ``rescale_to_median`` scales non-zero deltas to; 0.0 if all are zero."""
    nz = [n for n in (d.norm() for d in deltas) if n.item() > 0]
    if not nz:
        return 0.0
    return float(torch.tensor(float(np.median([n.item() for n in nz])), dtype=nz[0].dtype))


def rescale_to_median(deltas: list[torch.Tensor]) -> list[torch.Tensor]:
    """Scale each non-zero delta to the median norm of the non-zero deltas.

    Returns new tensors; zero deltas stay exactly zero.
    """
    norms = [d.norm() for d in deltas]
    nz = [n for n in norms if n.item() > 0]
    if not nz:
        return [d.clone() for d in deltas]
    target = torch.tensor(float(np.median([n.item() for n in nz])), dtype=nz[0].dtype)
    out = []
    for d, n in zip(deltas, norms):
        if n.item() > 0:
            out.append(d * (target / n) if not torch.equal(target, n) else d.clone())
        else:
            out.append(d.clone())
    return out
