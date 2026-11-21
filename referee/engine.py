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
from referee.data import load_agnews, node_datasets, partition, split_device, split_hash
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
    split_hash: str | None = None  # fingerprint of this device's rows (data.split_hash)


class _RealFactory:
    """facebook/opt-125m + AG News, with the same interface as a test factory."""

    def __init__(self):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.label_ids = label_token_ids(self.tokenizer)
        self.pad_token_id = self.tokenizer.pad_token_id

    def data(self, cfg):
        return load_agnews(cfg, self.tokenizer)

    def node_data(self, cfg, idx: int) -> dict:
        """One device's rows only, tokenised once and cached on disk."""
        return node_datasets(cfg, idx, self.tokenizer)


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


def _check_quant(quant: str, base_factory) -> None:
    if base_factory is not None and quant != "fp32":
        raise ValueError(
            f"infer_quant={quant!r} is not supported with a base_factory; use 'fp32'")


def _load_partition(cfg: RunConfig, base_factory=None):
    """(factory, training set, per-device row indices); deterministic in ``cfg``."""
    factory = base_factory if base_factory is not None else _RealFactory()
    train_ds, _test_ds = factory.data(cfg)  # official test set unused in Phase 1
    labels = np.asarray(train_ds["label"])
    parts = partition(labels, cfg.n_devices, cfg.dirichlet_alpha, cfg.big_share, cfg.seed)
    return factory, train_ds, parts, labels


def _make_device(cfg: RunConfig, i: int, train_ds, part, model, factory, labels) -> Device:
    split = split_device(part, cfg.seed + i)
    trainer = i < cfg.n_trainers
    tr = train_ds.select(split["train"].tolist())
    return Device(
        idx=i, is_trainer=trainer, model=model,
        train=tr if trainer else None,
        val=train_ds.select(split["val"].tolist()),
        test=train_ds.select(split["test"].tolist()),
        n_train=len(tr), label_ids=list(factory.label_ids),
        pad_token_id=int(factory.pad_token_id), split_hash=split_hash(split, labels),
    )


def _setup(cfg: RunConfig, base_factory=None):
    _check_quant(cfg.infer_quant, base_factory)
    device = _device_for(base_factory)
    factory, train_ds, parts, labels = _load_partition(cfg, base_factory)

    fp32_model = _make_model(factory, "fp32", device, cfg.seed)
    infer_model = (_make_model(factory, cfg.infer_quant, device, cfg.seed)
                   if cfg.n_infer_only > 0 else None)

    devices = [_make_device(cfg, i, train_ds, idx, fp32_model if i < cfg.n_trainers else infer_model,
                            factory, labels)
               for i, idx in enumerate(parts)]
    return devices, fp32_model


def build_node_device(cfg: RunConfig, idx: int, base_factory=None,
                      infer_quant: str | None = None) -> Device:
    """Device ``idx`` alone, with its own model, as one federated node builds it.

    Same data split as ``build_devices(cfg)[idx]``; the model is fp32 for a trainer and
    ``infer_quant`` (default ``cfg.infer_quant``) for an inference-only device. With the
    real model the rows come from ``data.node_datasets`` (only this device's rows are
    tokenised, cached on disk), so a fresh process rebuilds the device cheaply.
    """
    if not 0 <= idx < cfg.n_devices:
        raise ValueError(f"device idx {idx} out of range for {cfg.n_devices} devices")
    quant = "fp32" if idx < cfg.n_trainers else (infer_quant or cfg.infer_quant)
    _check_quant(quant, base_factory)
    factory = base_factory if base_factory is not None else _RealFactory()
    if hasattr(factory, "node_data"):
        nd = factory.node_data(cfg, idx)
        model = _make_model(factory, quant, _device_for(base_factory), cfg.seed)
        return Device(idx=idx, is_trainer=idx < cfg.n_trainers, model=model, train=nd["train"],
                      val=nd["val"], test=nd["test"], n_train=nd["n_train"],
                      label_ids=list(factory.label_ids), pad_token_id=int(factory.pad_token_id),
                      split_hash=nd["split_hash"])
    _, train_ds, parts, labels = _load_partition(cfg, factory)
    model = _make_model(factory, quant, _device_for(base_factory), cfg.seed)
    return _make_device(cfg, idx, train_ds, parts[idx], model, factory, labels)


def build_server_eval(cfg: RunConfig, base_factory=None):
    """(fp32 model, per-device test batches, label ids, per-device split hashes) for the
    engine's test metrics and the partition check against the nodes."""
    factory, train_ds, parts, labels = _load_partition(cfg, base_factory)
    model = _make_model(factory, "fp32", _device_for(base_factory), cfg.seed)
    devices = [_make_device(cfg, i, train_ds, idx, model, factory, labels)
               for i, idx in enumerate(parts)]
    return (model, _test_batches(devices, cfg, int(factory.pad_token_id)),
            list(factory.label_ids), [dv.split_hash for dv in devices])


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


# ---- per-round steps, shared by run_round and the Flower app (referee.flower_app) ----

def draw_round(rng: np.random.Generator, cfg: RunConfig, n_val: list[int],
               n_train: list[int | None]) -> tuple[list[np.ndarray], dict[int, list[np.ndarray]]]:
    """All of a round's random row indices, in the engine's fixed draw order.

    First one validation batch per device (device order), then ``_steps`` training
    batches for every trainer (``n_train[i] is not None``), trainer by trainer. Returns
    ``(val_idx per device, {trainer idx: [batch indices per step]})``.
    """
    val_idx = [_draw(rng, n, cfg.score_batch) for n in n_val]
    train_idx: dict[int, list[np.ndarray]] = {}
    for i, n in enumerate(n_train):
        if n is None:
            continue
        train_idx[i] = [_draw(rng, n, cfg.train_batch) for _ in range(_steps(cfg, i))]
    return val_idx, train_idx


def device_propose(d: Device, b_global: torch.Tensor, train_idx: list[np.ndarray],
                   cfg: RunConfig) -> torch.Tensor:
    """Device side of Propose: ``len(train_idx)`` local steps from ``b_global``."""
    batches = [collate(d.train, ix, d.pad_token_id) for ix in train_idx]
    return train_proposal(d.model, b_global, batches, len(train_idx), cfg.lr, d.label_ids)


def device_score(d: Device, b_global: torch.Tensor, scored: list[torch.Tensor],
                 val_idx: np.ndarray, own_idx: int | None) -> ScoreRow:
    """Device side of Score: paired gains of ``scored`` on the device's validation batch."""
    batch = collate(d.val, val_idx, d.pad_token_id)
    return score_proposals(d.model, b_global, scored, batch, d.label_ids, own_idx=own_idx)


def device_loss_at(d: Device, b: torch.Tensor, val_idx: np.ndarray) -> float:
    """Mean validation-batch loss at ``b`` (used for the realised gain)."""
    return _mean_loss(d.model, b, collate(d.val, val_idx, d.pad_token_id), d.label_ids)


def screen_proposal(idx: int, delta: torch.Tensor, notes: list[str],
                    shape: torch.Size | None = None) -> bool:
    """True if device ``idx``'s proposal is usable; otherwise append the reason to
    ``notes``. A non-finite (or, when ``shape`` is given, wrongly shaped) proposal
    counts as absent."""
    if shape is not None and tuple(delta.shape) != tuple(shape):
        notes.append(f"dropped proposal of shape {tuple(delta.shape)} from device {idx}")
        return False
    if not torch.isfinite(delta).all():
        notes.append(f"dropped non-finite proposal from device {idx}")
        return False
    return True


def own_index(owner: list[int], idx: int) -> int | None:
    """Position of device ``idx``'s own proposal among the proposals, or None."""
    return owner.index(idx) if idx in owner else None


def realised_gain(row: ScoreRow | None, loss_at_new_b: float | None) -> float:
    """Base loss minus the same batch's loss at the new B (NaN if either is missing)."""
    if row is None or loss_at_new_b is None:
        return float("nan")
    return row.base_loss - loss_at_new_b


def server_mix(r: int, rows: list[ScoreRow | None], raw: list[torch.Tensor], owner: list[int],
               n_examples: list[int], excess_state: np.ndarray, cfg: RunConfig,
               audit: AuditLog, b_global: torch.Tensor, notes: list[str] = (),
               last_excess: np.ndarray | None = None) -> torch.Tensor:
    """Server side of a round: excess, mix, leave-one-out, audit record; returns new B.

    ``rows[i] is None`` marks device i absent this round (never the case in the
    in-process engine). ``excess_state`` NaN entries of present devices are filled in
    place with this round's base loss. ``last_excess`` (updated in place) holds each
    device's last excess: an absent device's excess is taken from it (the plan's fill
    rule: its row gets the minimum present ``c`` and keeps its last excess), both for
    the mix and for leave-one-out; without it an absent row's excess is NaN and
    ``solve_mix`` drops that row.
    """
    n, k = len(rows), len(raw)
    present = np.array([row is not None for row in rows], dtype=bool)
    gains = np.full((n, k), np.nan)
    se = np.full((n, k), np.nan)
    base = np.full(n, np.nan)
    for i, row in enumerate(rows):
        if row is not None:
            gains[i] = np.asarray(row.gains, dtype=np.float64).reshape(k)
            se[i] = np.asarray(row.se, dtype=np.float64).reshape(k)
            base[i] = row.base_loss

    # 5. excess loss relative to each device's first-round base loss
    unset = np.isnan(excess_state) & present
    excess_state[unset] = base[unset]
    excess = base - excess_state
    if last_excess is not None:
        excess[~present] = last_excess[~present]
        seen = present & np.isfinite(excess)
        last_excess[seen] = excess[seen]

    # 6-7. mix and leave-one-out influence
    if k == 0:
        update = torch.zeros_like(b_global)
        mix = MixResult(w=np.zeros(0), predicted=np.full(n, np.nan), objective=float("nan"),
                        used_rows=np.array([], dtype=int), note="no proposals")
        loo = np.zeros(n)
    else:
        update, mix = aggregate(cfg.arm, raw, list(n_examples), rows, excess, cfg.n_trainers, cfg)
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
    return b_new


def run_round(r: int, devices: list[Device], b_global: torch.Tensor, excess_state: np.ndarray,
              cfg: RunConfig, audit: AuditLog, rng: np.random.Generator) -> torch.Tensor:
    """Run round ``r`` and return the new ``b_global``.

    ``excess_state`` holds each device's reference loss; NaN entries are filled in place
    with this round's base loss (so on the first round excess is 0).
    """
    if devices[0].label_ids is None:
        raise ValueError("devices carry no label_ids; build them with build_devices")
    b_global = b_global.detach().float().cpu()

    # 1. every random draw of the round (seeded, fixed device order)
    val_idx, train_idx = draw_round(rng, cfg, [len(d.val) for d in devices],
                                    [len(d.train) if d.is_trainer else None for d in devices])

    # 2. local proposals from every trainer
    raw, owner, notes = [], [], []
    for d in devices:
        if not d.is_trainer:
            continue
        delta = device_propose(d, b_global, train_idx[d.idx], cfg)
        # 3. a non-finite proposal counts as absent
        if not screen_proposal(d.idx, delta, notes):
            continue
        raw.append(delta)
        owner.append(d.idx)

    # 4. every device scores the median-rescaled proposals on its own validation batch
    scored = rescale_to_median(raw) if raw else []
    rows = [device_score(d, b_global, scored, val_idx[i], own_index(owner, d.idx))
            for i, d in enumerate(devices)]

    # 5-8. excess, mix, leave-one-out, audit
    b_new = server_mix(r, rows, raw, owner, [devices[i].n_train for i in owner], excess_state,
                       cfg, audit, b_global, notes)

    # 9. realised gain: the same validation batch re-evaluated at the new B
    realised = np.array([realised_gain(row, device_loss_at(d, b_new, val_idx[i]))
                         for i, (d, row) in enumerate(zip(devices, rows))])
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


def seed_all(cfg: RunConfig) -> np.random.Generator:
    """Seed Python, NumPy and torch from ``cfg.seed``; return the round-draw generator."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    return np.random.default_rng(cfg.seed)


def prepare_run_dir(cfg: RunConfig) -> Path:
    """Create ``out_dir/name``, drop stale logs and write config.json."""
    d = Path(cfg.out_dir) / cfg.name
    d.mkdir(parents=True, exist_ok=True)
    for stale in ("metrics.jsonl", "audit.jsonl", "nodes.jsonl"):
        (d / stale).unlink(missing_ok=True)
    cfg.to_json(d / "config.json")
    return d


def begin_run(cfg: RunConfig) -> tuple[np.random.Generator, Path]:
    """Seed everything and prepare the run directory: ``(round rng, run dir)``."""
    rng = seed_all(cfg)
    return rng, prepare_run_dir(cfg)


def log_metrics(d: Path, r: int, model, b: torch.Tensor, test_batches, label_ids,
                seconds: float) -> None:
    """Append round ``r``'s per-device test loss/accuracy at ``b`` to metrics.jsonl."""
    loss, acc = _evaluate(model, b, test_batches, label_ids)
    with open(Path(d) / "metrics.jsonl", "a") as f:
        f.write(json.dumps({"round": r, "test_loss": loss, "test_acc": acc,
                            "seconds": seconds}) + "\n")


def run(cfg: RunConfig, base_factory=None) -> Path:
    """Run ``cfg.rounds`` rounds and write config.json, metrics.jsonl and audit.jsonl."""
    rng, d = begin_run(cfg)

    devices, fp32_model = _setup(cfg, base_factory)
    label_ids = devices[0].label_ids
    audit = AuditLog(d / "audit.jsonl")
    test_batches = _test_batches(devices, cfg, devices[0].pad_token_id)
    b = get_b(fp32_model)  # b_0 (all zeros: PEFT initialises lora_B to zero)
    excess_state = np.full(len(devices), np.nan)

    log_metrics(d, 0, fp32_model, b, test_batches, label_ids, 0.0)
    for r in range(1, cfg.rounds + 1):
        t0 = time.perf_counter()
        b = run_round(r, devices, b, excess_state, cfg, audit, rng)
        # seconds covers the protocol round only (propose, score, mix, audit, realised),
        # not the test-set evaluation below.
        log_metrics(d, r, fp32_model, b, test_batches, label_ids, time.perf_counter() - t0)
    return d
