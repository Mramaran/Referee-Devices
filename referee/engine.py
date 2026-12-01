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

import torch.nn.functional as F

from referee.arms import aggregate
from referee.audit import AuditLog, leave_one_out
from referee.config import RunConfig, rows_for_arm
from referee.data import (_hf_agnews, dataset_source, load_agnews, node_datasets, partition,
                          split_device, split_hash, token_fingerprint)
from referee.mix import MixResult
from referee.model import (MODEL_NAME, _label_logits, build_model, get_b, label_loss,
                           label_token_ids, set_b)
from referee.propose import expand_scales, rescale_to_median, train_proposal
from referee.score import HARM_SENTINEL, ScoreRow, score_proposals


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
    quant: str = "fp32"            # quantisation of this device's model

    def token_fp(self) -> str:
        """Fingerprint of this device's tokenised val/test rows (data.token_fingerprint)."""
        return token_fingerprint(self.val, self.test)

    def torch_device(self) -> str:
        return next(self.model.parameters()).device.type


class _RealFactory:
    """facebook/opt-125m + AG News, with the same interface as a test factory."""

    def __init__(self):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.label_ids = label_token_ids(self.tokenizer)
        self.pad_token_id = self.tokenizer.pad_token_id
        self.source = {"source": "not loaded yet"}

    def data(self, cfg):
        """(train, None): the official test split is unused in Phase 1, so not tokenised."""
        raw = _hf_agnews()
        self.source = dataset_source(raw)
        return load_agnews(cfg, self.tokenizer, raw=raw, with_test=False)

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


def factory_source(factory) -> dict:
    """Which dataset a factory loaded (``_RealFactory.source``), for the run's data.json."""
    return dict(getattr(factory, "source", None) or {"source": type(factory).__name__})


def _check_quant(quant: str, base_factory) -> None:
    if base_factory is not None and quant != "fp32":
        raise ValueError(
            f"infer_quant={quant!r} is not supported with a base_factory; use 'fp32'")


def _load_partition(cfg: RunConfig, base_factory=None):
    """(factory, training set, per-device row indices); deterministic in ``cfg``."""
    factory = base_factory if base_factory is not None else _RealFactory()
    train_ds, _test_ds = factory.data(cfg)  # official test set unused in Phase 1 (may be None)
    labels = np.asarray(train_ds["label"])
    parts = partition(labels, cfg.n_devices, cfg.dirichlet_alpha, cfg.big_share, cfg.seed)
    return factory, train_ds, parts, labels


def _make_device(cfg: RunConfig, i: int, train_ds, part, model, factory, labels,
                 quant: str = "fp32") -> Device:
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
        quant=quant,
    )


def _setup(cfg: RunConfig, base_factory=None):
    """``(devices, fp32 model, dataset source)`` for an in-process run."""
    _check_quant(cfg.infer_quant, base_factory)
    device = _device_for(base_factory)
    factory, train_ds, parts, labels = _load_partition(cfg, base_factory)

    fp32_model = _make_model(factory, "fp32", device, cfg.seed)
    infer_model = (_make_model(factory, cfg.infer_quant, device, cfg.seed)
                   if cfg.n_infer_only > 0 else None)

    devices = [_make_device(cfg, i, train_ds, idx, fp32_model if i < cfg.n_trainers else infer_model,
                            factory, labels, "fp32" if i < cfg.n_trainers else cfg.infer_quant)
               for i, idx in enumerate(parts)]
    return devices, fp32_model, factory_source(factory)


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
                      split_hash=nd["split_hash"], quant=quant)
    _, train_ds, parts, labels = _load_partition(cfg, factory)
    model = _make_model(factory, quant, _device_for(base_factory), cfg.seed)
    return _make_device(cfg, idx, train_ds, parts[idx], model, factory, labels, quant)


@dataclass
class ServerEval:
    """What the Flower ServerApp needs: the fp32 model and test batches for the engine's
    test metrics, and each device's split hash and token fingerprint (checked at hello)."""
    model: Any
    test_batches: list
    label_ids: list[int]
    split_hashes: list[str]
    token_fps: list[str]
    source: dict


def build_server_eval(cfg: RunConfig, base_factory=None) -> ServerEval:
    factory, train_ds, parts, labels = _load_partition(cfg, base_factory)
    model = _make_model(factory, "fp32", _device_for(base_factory), cfg.seed)
    devices = [_make_device(cfg, i, train_ds, idx, model, factory, labels)
               for i, idx in enumerate(parts)]
    return ServerEval(model, _test_batches(devices, cfg, int(factory.pad_token_id)),
                      list(factory.label_ids), [dv.split_hash for dv in devices],
                      [dv.token_fp() for dv in devices], factory_source(factory))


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


MONITOR_DOMAIN = 0x6D6F6E  # "mon": spawn-key domain of the monitor-batch streams


def monitor_idx(cfg: RunConfig, idx: int, n_val: int) -> np.ndarray:
    """Device ``idx``'s fixed MONITOR batch: ``min(score_batch, n_val)`` validation rows
    from a generator seeded with ``cfg.seed`` and the domain-separating spawn key
    ``(MONITOR_DOMAIN, idx)``, separate from the round RNG (whose draw sequence is
    therefore unchanged). A plain ``default_rng([seed, idx])`` would NOT do: numpy pads
    seed entropy with zero words, so for ``idx == 0`` it is the round stream
    ``default_rng(seed)`` itself and device 0's monitor batch would equal its round-1
    scoring batch. Excess and realised gain are measured on it, so both are deterministic
    functions of B. The engine and the Flower node both call this function."""
    g = np.random.default_rng(np.random.SeedSequence(int(cfg.seed),
                                                     spawn_key=(MONITOR_DOMAIN, int(idx))))
    return g.choice(n_val, size=min(cfg.score_batch, n_val), replace=False)


def device_monitor_loss(d: Device, b: torch.Tensor, cfg: RunConfig) -> float:
    """Mean loss of device ``d``'s own model at ``b`` on its monitor batch."""
    return device_loss_at(d, b, monitor_idx(cfg, d.idx, len(d.val)))


def device_score(d: Device, b_global: torch.Tensor, scored: list[torch.Tensor],
                 val_idx: np.ndarray, own_idx, cfg: RunConfig | None = None) -> ScoreRow:
    """Device side of Score: paired gains of ``scored`` on the device's validation batch.

    With ``cfg`` the row also carries ``monitor_loss`` at ``b_global`` (one more forward
    pass, on the device's monitor batch); the server turns it into excess.
    """
    batch = collate(d.val, val_idx, d.pad_token_id)
    row = score_proposals(d.model, b_global, scored, batch, d.label_ids, own_idx=own_idx)
    if cfg is not None:
        row.monitor_loss = device_monitor_loss(d, b_global, cfg)
    return row


def device_loss_at(d: Device, b: torch.Tensor, val_idx: np.ndarray) -> float:
    """Mean loss on validation rows ``val_idx`` at ``b`` (verify step, monitor batch)."""
    return _mean_loss(d.model, b, collate(d.val, val_idx, d.pad_token_id), d.label_ids)


def finite_or_nan(x) -> float:
    x = float(x)
    return x if np.isfinite(x) else float("nan")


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


def round_scales(cfg: RunConfig) -> tuple[float, ...]:
    """The step ladder of this run: ``cfg.scales`` for the referee arms, full size only
    for the others (their mix reads no scores, so they are unchanged by the ladder)."""
    return cfg.scales if cfg.arm in ("referee", "referee_trainers_only") else (1.0,)


def own_columns(col_owner: list[int], idx: int) -> list[int] | None:
    """Columns (proposal x scale) that are device ``idx``'s own proposal, or None."""
    return [j for j, o in enumerate(col_owner) if o == idx] or None


def own_index(owner: list[int], idx: int) -> int | None:
    """Position of device ``idx``'s own proposal among the proposals, or None."""
    return owner.index(idx) if idx in owner else None


def verify_gain(row: ScoreRow | None, loss_at_new_b: float | None) -> float:
    """Verify step: base loss minus the same scoring batch's loss at the new B (NaN if
    either is missing)."""
    if row is None or loss_at_new_b is None:
        return float("nan")
    return row.base_loss - loss_at_new_b


def set_reference(excess_state: np.ndarray, idx: int, loss: float | None) -> bool:
    """Set device ``idx``'s excess reference (monitor loss at b_0) if still unset and
    ``loss`` is finite; never from a non-finite value. True if it was set."""
    if loss is None or not np.isnan(excess_state[idx]) or not np.isfinite(loss):
        return False
    excess_state[idx] = float(loss)
    return True


def finish_realised(r: int, last_monitor: np.ndarray, monitor_after, audit: AuditLog) -> None:
    """Realised gain of round ``r``: monitor loss before minus after its update."""
    after = np.asarray(monitor_after, dtype=np.float64)
    audit.set_realised(r, np.asarray(last_monitor, dtype=np.float64) - after)


def server_mix(r: int, rows: list[ScoreRow | None], raw: list[torch.Tensor], owner: list[int],
               n_examples: list[int], excess_state: np.ndarray, cfg: RunConfig,
               audit: AuditLog, b_global: torch.Tensor, notes: list[str] = (),
               last_excess: np.ndarray | None = None,
               last_monitor: np.ndarray | None = None) -> torch.Tensor:
    """Server side of a round: excess, mix, leave-one-out, audit record; returns new B.

    ``rows[i] is None`` marks device i absent this round. ``excess_state[i]`` is device
    i's reference, its monitor loss at b_0 (NaN if unknown); this round's excess is
    ``rows[i].monitor_loss - excess_state[i]``, the monitor loss being measured at
    ``b_global`` on the device's fixed monitor batch (``monitor_idx``).

    Fill rule: a device whose excess is not available this round (absent, or a
    non-finite value) takes its last excess from ``last_excess`` (updated in place), or
    0 if it never had one this run (its excess at b_0 by definition); an absent row then
    gets the per-proposal minimum present score (``solve_mix``). Without ``last_excess``
    every device counts as never seen.

    ``last_monitor`` (updated in place) holds the previous round's monitor losses: when
    given and ``r > 1`` the realised gain of round ``r - 1`` (monitor loss at its start
    minus at its end, i.e. at this round's start) is written to the audit log.
    """
    scales = round_scales(cfg)
    col_owner = expand_scales(list(owner), scales)   # one entry per scored column
    n, k = len(rows), len(col_owner)
    notes = list(notes)
    present = np.array([row is not None for row in rows], dtype=bool)
    gains = np.full((n, k), np.nan)
    se = np.full((n, k), np.nan)
    monitor = np.full(n, np.nan)
    for i, row in enumerate(rows):
        if row is not None:
            gains[i] = np.asarray(row.gains, dtype=np.float64).reshape(k)
            se[i] = np.asarray(row.se, dtype=np.float64).reshape(k)
            monitor[i] = finite_or_nan(getattr(row, "monitor_loss", float("nan")))
    sentinel = np.argwhere(gains == HARM_SENTINEL)
    if sentinel.size:
        notes.append("non-finite proposal loss scored as gain %g: %s" % (
            HARM_SENTINEL, ", ".join(f"device {i} proposal {j}" for i, j in sentinel.tolist())))

    # 5. excess: monitor loss now minus at b_0 (fill rule for missing values)
    with np.errstate(invalid="ignore"):
        excess = monitor - excess_state
    prev = np.zeros(n) if last_excess is None else np.where(np.isnan(last_excess), 0.0, last_excess)
    missing = ~np.isfinite(excess)
    bad_present = np.flatnonzero(present & missing)
    if bad_present.size:
        notes.append(f"no finite excess for present devices {bad_present.tolist()}; "
                     "used their last excess (0 if none)")
    excess[missing] = prev[missing]
    if last_excess is not None:
        last_excess[~missing] = excess[~missing]
    if last_monitor is not None:
        if r > 1:
            finish_realised(r - 1, last_monitor, monitor, audit)
        last_monitor[:] = monitor

    # 6-7. mix and leave-one-out influence
    if len(raw) == 0:
        update = torch.zeros_like(b_global)
        mix = MixResult(w=np.zeros(0), predicted=np.full(n, np.nan), objective=float("nan"),
                        used_rows=np.array([], dtype=int), note="no proposals")
        loo = np.zeros(n)
    else:
        update, mix = aggregate(cfg.arm, raw, list(n_examples), rows, excess, cfg.n_trainers, cfg,
                                owner=col_owner, scales=scales)
        if cfg.arm in ("referee", "referee_trainers_only"):
            sl = rows_for_arm(cfg.arm, cfg.n_trainers)
            loo = np.zeros(n)
            loo[sl] = leave_one_out(excess[sl], gains[sl], se[sl], cfg, present[sl], owners=col_owner)
            pred = np.full(n, np.nan)
            pred[:len(mix.predicted)] = mix.predicted
            mix = dataclasses.replace(mix, predicted=pred)
        else:
            loo = np.zeros(n)
    if notes:
        mix = dataclasses.replace(mix, note="; ".join(x for x in [mix.note, *notes] if x))
    b_new = b_global + update.detach().float().cpu()
    own_weight = np.zeros(n)
    extra = {}
    if len(scales) > 1:
        # own_weight = the proposer's effective step: sum over its columns of w x scale
        col_scale = np.tile(np.asarray(scales, dtype=np.float64), len(owner))
        for j, i in enumerate(col_owner):
            own_weight[i] += float(mix.w[j]) * col_scale[j]
        extra = {"scales": list(scales), "col_scale": col_scale}
    else:
        for j, i in enumerate(owner):
            own_weight[i] = float(mix.w[j])

    # 8. full N-row audit record
    audit.write(r, mix, excess, gains, se, loo,
                proposer_norms=[float(x.norm()) for x in raw], present=present.tolist(),
                owner=[int(i) for i in col_owner], own_weight=own_weight, monitor_loss=monitor,
                **extra)
    return b_new


def monitor_reference(devices: list[Device], b0: torch.Tensor, cfg: RunConfig) -> np.ndarray:
    """Every device's excess reference: its monitor loss at ``b0`` (NaN if non-finite)."""
    return np.array([finite_or_nan(device_monitor_loss(d, b0, cfg)) for d in devices])


def run_round(r: int, devices: list[Device], b_global: torch.Tensor, excess_state: np.ndarray,
              cfg: RunConfig, audit: AuditLog, rng: np.random.Generator,
              last_excess: np.ndarray | None = None,
              last_monitor: np.ndarray | None = None) -> torch.Tensor:
    """Run round ``r`` and return the new ``b_global``.

    ``excess_state`` holds each device's reference (monitor loss at b_0, from
    ``monitor_reference``); in round 1 (B is still b_0) entries left NaN are filled from
    this round's monitor losses when finite. ``last_excess`` / ``last_monitor`` carry the
    fill rule and the realised gain across rounds (see ``server_mix``); ``run`` passes
    them. The realised gain of the last round (``r == cfg.rounds``) is measured after its
    update.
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

    # 4. every device scores the median-rescaled proposals on its own validation batch,
    #    plus its monitor loss at b_global
    scales = round_scales(cfg)
    scored = expand_scales(rescale_to_median(raw), scales) if raw else []
    col_owner = expand_scales(owner, scales)
    rows = [device_score(d, b_global, scored, val_idx[i], own_columns(col_owner, d.idx), cfg)
            for i, d in enumerate(devices)]
    if r == 1:
        for i, row in enumerate(rows):
            set_reference(excess_state, i, row.monitor_loss)

    # 5-8. excess, mix, leave-one-out, audit (and round r-1's realised gain)
    n = len(devices)
    last_monitor = np.full(n, np.nan) if last_monitor is None else last_monitor
    b_new = server_mix(r, rows, raw, owner, [devices[i].n_train for i in owner], excess_state,
                       cfg, audit, b_global, notes, last_excess=last_excess,
                       last_monitor=last_monitor)

    # 9. verify step: the same scoring batch re-evaluated at the new B
    verify = np.array([verify_gain(row, device_loss_at(d, b_new, val_idx[i]))
                       for i, (d, row) in enumerate(zip(devices, rows))])
    audit.set_verify(r, verify)
    # 10. last round: its realised gain needs the monitor loss after the update
    if r == cfg.rounds:
        finish_realised(r, last_monitor, [device_monitor_loss(d, b_new, cfg) for d in devices], audit)
    return b_new


def _test_batches(devices, cfg, pad_token_id):
    out = []
    for d in devices:
        idx = np.arange(len(d.test))
        out.append([collate(d.test, idx[s:s + cfg.score_batch], pad_token_id)
                    for s in range(0, len(idx), cfg.score_batch)])
    return out


def _evaluate(model, b, test_batches, label_ids) -> tuple[list[float], list[float]]:
    """Mean per-example test loss and accuracy per device, fp32 model at ``b``; loss and
    accuracy come from one forward pass per batch."""
    losses, accs = [], []
    with torch.no_grad():
        set_b(model, b)
        for batches in test_batches:
            tot_loss, tot_correct, tot_n = 0.0, 0.0, 0
            for batch in batches:
                nb = batch["label"].shape[0]
                logits = _label_logits(model, batch, label_ids)
                target = batch["label"].to(logits.device)
                tot_loss += float(F.cross_entropy(logits, target, reduction="none").double().sum().item())
                tot_correct += float((logits.argmax(-1) == target).float().mean().item()) * nb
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


RUN_FILES = ("metrics.jsonl", "audit.jsonl", "nodes.jsonl", "nodes.json", "data.json",
             "run_summary.json")


def prepare_run_dir(cfg: RunConfig) -> Path:
    """Create ``out_dir/name``, drop stale logs and write config.json."""
    d = Path(cfg.out_dir) / cfg.name
    d.mkdir(parents=True, exist_ok=True)
    for stale in RUN_FILES:
        (d / stale).unlink(missing_ok=True)
    cfg.to_json(d / "config.json")
    return d


def begin_run(cfg: RunConfig) -> tuple[np.random.Generator, Path]:
    """Seed everything and prepare the run directory: ``(round rng, run dir)``."""
    rng = seed_all(cfg)
    return rng, prepare_run_dir(cfg)


def log_metrics(d: Path, r: int, model, b: torch.Tensor, test_batches, label_ids,
                seconds: float) -> None:
    """Append round ``r``'s per-device test loss/accuracy at ``b`` to metrics.jsonl.

    ``seconds`` is the protocol round (propose, score, mix, audit, verify/realised);
    ``eval_seconds`` is this test evaluation."""
    t0 = time.perf_counter()
    loss, acc = _evaluate(model, b, test_batches, label_ids)
    with open(Path(d) / "metrics.jsonl", "a") as f:
        f.write(json.dumps({"round": r, "test_loss": loss, "test_acc": acc,
                            "seconds": seconds,
                            "eval_seconds": time.perf_counter() - t0}) + "\n")


def write_data_info(d: Path, split_hashes, token_fps, source: dict) -> None:
    """data.json: per-device split hashes, token fingerprints and the dataset loaded."""
    (Path(d) / "data.json").write_text(json.dumps(
        {"split_hashes": list(split_hashes), "token_fingerprints": list(token_fps),
         "dataset": source}, indent=2))


def write_run_summary(d: Path, wall_seconds: float, setup_seconds: float, rounds: int) -> None:
    """run_summary.json: total wall time of the run (setup, every round, every evaluation)."""
    (Path(d) / "run_summary.json").write_text(json.dumps(
        {"wall_seconds": wall_seconds, "setup_seconds": setup_seconds, "rounds": rounds}, indent=2))


def run(cfg: RunConfig, base_factory=None) -> Path:
    """Run ``cfg.rounds`` rounds; writes config.json, data.json, metrics.jsonl, audit.jsonl
    and run_summary.json."""
    t_start = time.perf_counter()
    rng, d = begin_run(cfg)

    devices, fp32_model, source = _setup(cfg, base_factory)
    write_data_info(d, [dv.split_hash for dv in devices], [dv.token_fp() for dv in devices], source)
    label_ids = devices[0].label_ids
    audit = AuditLog(d / "audit.jsonl")
    test_batches = _test_batches(devices, cfg, devices[0].pad_token_id)
    b = get_b(fp32_model)  # b_0 (all zeros: PEFT initialises lora_B to zero)
    excess_state = monitor_reference(devices, b, cfg)
    last_excess = np.full(len(devices), np.nan)
    last_monitor = np.full(len(devices), np.nan)
    setup_seconds = time.perf_counter() - t_start

    log_metrics(d, 0, fp32_model, b, test_batches, label_ids, 0.0)
    for r in range(1, cfg.rounds + 1):
        t0 = time.perf_counter()
        b = run_round(r, devices, b, excess_state, cfg, audit, rng, last_excess, last_monitor)
        # seconds covers the protocol round only (propose, score, mix, audit, verify,
        # realised), not the test-set evaluation below (that is eval_seconds).
        log_metrics(d, r, fp32_model, b, test_batches, label_ids, time.perf_counter() - t0)
    write_run_summary(d, time.perf_counter() - t_start, setup_seconds, cfg.rounds)
    return d
