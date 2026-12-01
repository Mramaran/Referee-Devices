"""Local proposal training and median-norm rescaling."""
from __future__ import annotations

from itertools import islice
from typing import Iterable

import numpy as np
import torch

from referee.model import get_b, label_loss, set_b


def train_proposal(model, b_global: torch.Tensor, batches: Iterable[dict], steps: int,
                   lr: float, label_ids: list[int]) -> torch.Tensor:
    """Run ``steps`` AdamW steps on lora_B from ``b_global``; return the delta.

    The model is left at ``b_global`` with no gradients stored.
    """
    b_start = b_global.detach().clone()
    params = [p for n, p in model.named_parameters() if "lora_B" in n and p.requires_grad]
    try:
        set_b(model, b_start)
        model.eval()
        opt = torch.optim.AdamW(params, lr=lr)
        for batch in islice(batches, max(int(steps), 0)):
            opt.zero_grad(set_to_none=True)
            label_loss(model, batch, label_ids).mean().backward()
            opt.step()
        delta = get_b(model) - b_start.float().cpu()
    finally:
        set_b(model, b_start)
        model.zero_grad(set_to_none=True)
    return delta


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


def expand_scales(items: list, scales=(1.0,)) -> list:
    """Step ladder columns: every tensor once per scale, proposal by proposal
    (``[s * d for d in items for s in scales]``). Non-tensors (owner ids) are repeated."""
    if tuple(scales) == (1.0,):
        return list(items)
    return [d * float(s) if isinstance(d, torch.Tensor) else d for d in items for s in scales]
