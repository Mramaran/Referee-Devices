"""Round engine: devices propose, every device scores, the arm mixes, the audit log records."""
from __future__ import annotations

import dataclasses
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from referee.arms import aggregate
from referee.audit import AuditLog, leave_one_out
from referee.config import RunConfig
from referee.data import load_agnews, partition, split_device
from referee.mix import MixResult
from referee.model import (MODEL_NAME, build_model, get_b, label_acc, label_loss,
                           label_token_ids, set_b)
from referee.propose import rescale_to_median, train_proposal
from referee.score import ScoreRow, score_proposals


@dataclass
class Device:
    idx: int
    is_trainer: bool
    model: Any
    train: Any  # datasets.Dataset | None (None for inference-only devices)
    val: Any
    test: Any
    n_train: int
    label_ids: list[int] | None = None  # label-token ids of the shared tokenizer
    pad_token_id: int = 0


class _RealFactory:
    """facebook/opt-125m + AG News, with the same interface as a test factory."""

    def __init__(self):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.label_ids = label_token_ids(self.tokenizer)
        self.pad_token_id = self.tokenizer.pad_token_id

    def data(self, cfg):
        return load_agnews(cfg, self.tokenizer)


def _make_model(factory, quant: str, device: str, a_seed: int):
    if isinstance(factory, _RealFactory):
        return build_model(quant, device, a_seed=a_seed)
    return build_model("fp32", device, base=factory.model(), a_seed=a_seed)


def _device_for(base_factory) -> str:
    return "cuda" if torch.cuda.is_available() and base_factory is None else "cpu"


def collate(ds, idx, pad_token_id: int) -> dict:
    """Right-padded batch of rows ``idx`` of ``ds``; attention_mask is 0 on padding."""
    rows = ds[[int(i) for i in idx]]
    seqs = rows["input_ids"]
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for j, s in enumerate(seqs):
        ids[j, :len(s)] = torch.as_tensor(s, dtype=torch.long)
        mask[j, :len(s)] = 1
    return {"input_ids": ids, "attention_mask": mask,
            "label": torch.as_tensor(rows["label"], dtype=torch.long)}


def build_devices(cfg: RunConfig, base_factory=None) -> list[Device]:
    """Partition the training set over ``cfg.n_devices`` devices and attach models.

    Trainers share one fp32 model; inference-only devices share one ``cfg.infer_quant``
    model. B is set before every use, so sharing is safe.
    """
    return _setup(cfg, base_factory)[0]


def _setup(cfg: RunConfig, base_factory=None):
    if base_factory is not None and cfg.infer_quant != "fp32":
        raise ValueError(
            f"infer_quant={cfg.infer_quant!r} is not supported with a base_factory; use 'fp32'")
    factory = base_factory if base_factory is not None else _RealFactory()
    device = _device_for(base_factory)
    train_ds, _test_ds = factory.data(cfg)  # official test set unused in Phase 1
    labels = np.asarray(train_ds["label"])
    parts = partition(labels, cfg.n_devices, cfg.dirichlet_alpha, cfg.big_share, cfg.seed)

    fp32_model = _make_model(factory, "fp32", device, cfg.seed)
    infer_model = (_make_model(factory, cfg.infer_quant, device, cfg.seed)
                   if cfg.n_infer_only > 0 else None)

    label_ids, pad_id = list(factory.label_ids), int(factory.pad_token_id)
    devices = []
    for i, idx in enumerate(parts):
        split = split_device(idx, cfg.seed + i)
        trainer = i < cfg.n_trainers
        tr = train_ds.select(split["train"].tolist())
        devices.append(Device(
            idx=i, is_trainer=trainer, model=fp32_model if trainer else infer_model,
            train=tr if trainer else None,
            val=train_ds.select(split["val"].tolist()),
            test=train_ds.select(split["test"].tolist()),
            n_train=len(tr), label_ids=label_ids, pad_token_id=pad_id,
        ))
    return devices, fp32_model


def _steps(cfg: RunConfig, i: int) -> int:
    if cfg.local_steps is not None:
        return int(cfg.local_steps[i])
    return 20 if i == 0 else 10


def _draw(rng: np.random.Generator, n: int, size: int) -> np.ndarray:
    return rng.choice(n, size=min(size, n), replace=False)


def _mean_loss(model, b: torch.Tensor, batch: dict, label_ids) -> float:
    with torch.no_grad():
        set_b(model, b)
        return float(label_loss(model, batch, label_ids).double().mean().item())


def run_round(r: int, devices: list[Device], b_global: torch.Tensor, excess_state: np.ndarray,
              cfg: RunConfig, audit: AuditLog, rng: np.random.Generator) -> torch.Tensor:
    """Run round ``r`` and return the new ``b_global``.

    ``excess_state`` holds each device's reference loss; NaN entries are filled in place
    with this round's base loss (so on the first round excess is 0).
    """
    label_ids, pad_token_id = devices[0].label_ids, devices[0].pad_token_id
    if label_ids is None:
        raise ValueError("devices carry no label_ids; build them with build_devices")
    n = len(devices)
    b_global = b_global.detach().float().cpu()

    # 1. one validation batch per device (seeded, fixed device order)
    val_batches = [collate(d.val, _draw(rng, len(d.val), cfg.score_batch), pad_token_id)
                   for d in devices]

    # 2. local proposals from every trainer
    raw, owner = [], []
    notes = []
    for d in devices:
        if not d.is_trainer:
            continue
        steps = _steps(cfg, d.idx)
        batches = [collate(d.train, _draw(rng, len(d.train), cfg.train_batch), pad_token_id)
                   for _ in range(steps)]
        delta = train_proposal(d.model, b_global, batches, steps, cfg.lr, label_ids)
        # 3. a non-finite proposal counts as absent
        if not torch.isfinite(delta).all():
            notes.append(f"dropped non-finite proposal from device {d.idx}")
            continue
        raw.append(delta)
        owner.append(d.idx)
    k = len(raw)

    # 4. every device scores the median-rescaled proposals on its own validation batch
    scored = rescale_to_median(raw) if k else []
    rows: list[ScoreRow] = []
    for d, batch in zip(devices, val_batches):
        own = owner.index(d.idx) if d.idx in owner else None
        rows.append(score_proposals(d.model, b_global, scored, batch, label_ids, own_idx=own))
    gains = np.array([row.gains for row in rows], dtype=np.float64).reshape(n, k)
    se = np.array([row.se for row in rows], dtype=np.float64).reshape(n, k)

    # 5. excess loss relative to each device's first-round base loss
    base = np.array([row.base_loss for row in rows], dtype=np.float64)
    unset = np.isnan(excess_state)
    excess_state[unset] = base[unset]
    excess = base - excess_state

    # 6-7. mix and leave-one-out influence
    present = np.ones(n, dtype=bool)
    if k == 0:
        update = torch.zeros_like(b_global)
        mix = MixResult(w=np.zeros(0), predicted=np.full(n, np.nan), objective=float("nan"),
                        used_rows=np.array([], dtype=int), note="no proposals")
        loo = np.zeros(n)
    else:
        n_examples = [devices[i].n_train for i in owner]
        update, mix = aggregate(cfg.arm, raw, n_examples, rows, excess, cfg.n_trainers, cfg)
        if cfg.arm == "referee":
            loo = leave_one_out(excess, gains, se, cfg, present)
        elif cfg.arm == "referee_trainers_only":
            m = cfg.n_trainers
            loo = np.zeros(n)
            loo[:m] = leave_one_out(excess[:m], gains[:m], se[:m], cfg, present[:m])
            pred = np.full(n, np.nan)
            pred[:len(mix.predicted)] = mix.predicted
            mix = dataclasses.replace(mix, predicted=pred)
        else:
            loo = np.zeros(n)
    if notes:
        mix = dataclasses.replace(mix, note="; ".join(x for x in [mix.note, *notes] if x))
    b_new = b_global + update.detach().float().cpu()

    # 8. full N-row audit record
    audit.write(r, mix, excess, gains, se, loo,
                proposer_norms=[float(x.norm()) for x in raw], present=present.tolist())

    # 9. realised gain: the same validation batch re-evaluated at the new B
    realised = np.array([row.base_loss - _mean_loss(d.model, b_new, batch, label_ids)
                         for d, row, batch in zip(devices, rows, val_batches)])
    audit.set_realised(r, realised)
    return b_new


def _test_batches(devices, cfg, pad_token_id):
    out = []
    for d in devices:
        idx = np.arange(len(d.test))
        out.append([collate(d.test, idx[s:s + cfg.score_batch], pad_token_id)
                    for s in range(0, len(idx), cfg.score_batch)])
    return out


def _evaluate(model, b, test_batches, label_ids) -> tuple[list[float], list[float]]:
    """Mean per-example test loss and accuracy per device, fp32 model at ``b``."""
    losses, accs = [], []
    with torch.no_grad():
        set_b(model, b)
        for batches in test_batches:
            tot_loss, tot_correct, tot_n = 0.0, 0.0, 0
            for batch in batches:
                nb = batch["label"].shape[0]
                tot_loss += float(label_loss(model, batch, label_ids).double().sum().item())
                tot_correct += label_acc(model, batch, label_ids) * nb
                tot_n += nb
            losses.append(tot_loss / max(tot_n, 1))
            accs.append(tot_correct / max(tot_n, 1))
    return losses, accs


def run(cfg: RunConfig, base_factory=None) -> Path:
    """Run ``cfg.rounds`` rounds and write config.json, metrics.jsonl and audit.jsonl."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    d = Path(cfg.out_dir) / cfg.name
    d.mkdir(parents=True, exist_ok=True)
    for stale in ("metrics.jsonl", "audit.jsonl"):
        (d / stale).unlink(missing_ok=True)
    cfg.to_json(d / "config.json")

    devices, fp32_model = _setup(cfg, base_factory)
    label_ids = devices[0].label_ids
    audit = AuditLog(d / "audit.jsonl")
    test_batches = _test_batches(devices, cfg, devices[0].pad_token_id)
    b = get_b(fp32_model)  # b_0 (all zeros: PEFT initialises lora_B to zero)
    excess_state = np.full(len(devices), np.nan)

    def log(r: int, seconds: float) -> None:
        loss, acc = _evaluate(fp32_model, b, test_batches, label_ids)
        with open(d / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"round": r, "test_loss": loss, "test_acc": acc,
                                "seconds": seconds}) + "\n")

    log(0, 0.0)
    for r in range(1, cfg.rounds + 1):
        t0 = time.perf_counter()
        b = run_round(r, devices, b, excess_state, cfg, audit, rng)
        # seconds covers the protocol round only (propose, score, mix, audit, realised),
        # not the test-set evaluation below.
        log(r, time.perf_counter() - t0)
    return d
