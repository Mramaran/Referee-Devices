from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

# Decision 5 prompt "Article: {text}\nTopic:". The prefix is tokenised without its
# trailing space and the body as " " + text, so the space merges into the first body
# token exactly as when the whole prompt is tokenised at once (byte-level BPE).
PROMPT_PREFIX = "Article:"
PROMPT_SUFFIX = "\nTopic:"
AGNEWS_SOURCE = "fancyzhx/ag_news"
NODE_CACHE_LAYOUT = 2  # bump when the cached rows' tokenisation changes


def partition(labels: np.ndarray, n_devices: int, alpha: float, big_share: float,
              seed: int, min_per_device: int = 64) -> list[np.ndarray]:
    """Device 0 gets a uniform random big_share; the rest is split over devices
    1..n-1 by per-class Dirichlet(alpha) proportions."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    n = len(labels)
    perm = rng.permutation(n)
    n_big = int(round(big_share * n))
    parts: list[list[int]] = [[] for _ in range(n_devices)]
    parts[0] = perm[:n_big].tolist()
    rest = perm[n_big:]
    others = n_devices - 1
    for c in np.unique(labels):
        cidx = rest[labels[rest] == c]  # already in random order
        props = rng.dirichlet([alpha] * others)
        cuts = (np.cumsum(props) * len(cidx)).astype(int)[:-1]
        for k, chunk in enumerate(np.split(cidx, cuts)):
            parts[k + 1].extend(chunk.tolist())
    # top up small devices from the currently largest of devices 1..n-1
    for k in range(1, n_devices):
        while len(parts[k]) < min_per_device:
            donor = max(range(1, n_devices), key=lambda j: len(parts[j]))
            if donor == k or len(parts[donor]) <= min_per_device:
                break
            parts[k].append(parts[donor].pop())
    return [np.array(sorted(p), dtype=np.int64) for p in parts]


def split_device(idx: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    idx = np.asarray(idx)
    perm = np.random.default_rng(seed).permutation(len(idx))
    shuffled = idx[perm]
    n = len(idx)
    n_val = int(round(0.15 * n))
    n_test = int(round(0.15 * n))
    return {
        "val": shuffled[:n_val],
        "test": shuffled[n_val:n_val + n_test],
        "train": shuffled[n_val + n_test:],
    }


def _hf_agnews():
    """AG News from the Hugging Face hub (``AGNEWS_SOURCE``); no silent fallback."""
    from datasets import load_dataset

    return load_dataset(AGNEWS_SOURCE)


def dataset_source(raw) -> dict:
    """Which AG News copy was loaded: hub id, the cached revision directory and row counts."""
    out = {"source": AGNEWS_SOURCE}
    try:
        train = raw["train"]
        files = getattr(train, "cache_files", None) or []
        if files:
            out["revision"] = Path(files[0]["filename"]).parent.name
        out["num_rows"] = {k: len(raw[k]) for k in raw}
        version = getattr(getattr(train, "info", None), "version", None)
        out["version"] = None if version is None else str(version)
    except Exception:  # noqa: BLE001 - provenance only
        pass
    return out


def token_fingerprint(*datasets) -> str:
    """sha256 (16 hex) of the ``input_ids`` of the given tokenised datasets, in order."""
    h = hashlib.sha256()
    for ds in datasets:
        h.update(b"|")
        for ids in ds["input_ids"]:
            h.update(np.asarray(ids, dtype=np.int64).tobytes())
            h.update(b";")
    return h.hexdigest()[:16]


def _tokenize(ds, tokenizer, max_len: int):
    from datasets import Dataset

    prefix = tokenizer(PROMPT_PREFIX, add_special_tokens=False)["input_ids"]
    suffix = tokenizer(PROMPT_SUFFIX, add_special_tokens=False)["input_ids"]
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    budget = max(max_len - len(bos) - len(prefix) - len(suffix), 1)
    ids_list, labels = [], []
    for text, label in zip(ds["text"], ds["label"]):
        body = tokenizer(" " + text, add_special_tokens=False)["input_ids"][:budget]
        ids_list.append(bos + prefix + body + suffix)
        labels.append(int(label))
    return Dataset.from_dict({
        "input_ids": ids_list,
        "attention_mask": [[1] * len(x) for x in ids_list],
        "label": labels,
    })


def load_agnews(cfg, tokenizer, raw=None, with_test: bool = True):
    """Return (train, test) tokenised with prompt 'Article: {text}\\nTopic:'.
    The article body is truncated so the trailing '\\nTopic:' is always kept. With
    ``with_test=False`` the official test split (unused in Phase 1) is not tokenised and
    ``None`` is returned in its place; the train rows are the same either way."""
    raw = _hf_agnews() if raw is None else raw
    rng = np.random.default_rng(cfg.seed)
    out = []
    for split, cap in (("train", cfg.max_train), ("test", cfg.max_test)):
        if split == "test" and not with_test:
            out.append(None)
            continue
        d = raw[split]
        n = len(d)
        pick = np.sort(rng.permutation(n)[:min(cap, n)])
        out.append(_tokenize(d.select(pick.tolist()), tokenizer, cfg.max_len))
    return out[0], out[1]


# ---- one node's data, for deployment (a fresh ClientApp process per Flower message) ----

def train_pick(cfg, n_rows: int) -> np.ndarray:
    """Rows of the official train split that ``load_agnews`` keeps (its first draw)."""
    rng = np.random.default_rng(cfg.seed)
    return np.sort(rng.permutation(n_rows)[:min(cfg.max_train, n_rows)])


def train_labels(cfg, raw_train=None) -> np.ndarray:
    """Labels of the training rows ``load_agnews`` keeps, in its order (no tokenising)."""
    raw = raw_train if raw_train is not None else _hf_agnews()["train"]
    return np.asarray(raw["label"])[train_pick(cfg, len(raw))]


def split_hash(split: dict[str, np.ndarray], labels: np.ndarray) -> str:
    """Fingerprint of a device's train/val/test rows (positions and labels)."""
    h = hashlib.sha256()
    labels = np.asarray(labels, dtype=np.int64)
    for name in ("train", "val", "test"):
        rows = np.asarray(split[name], dtype=np.int64)
        h.update(name.encode())
        h.update(rows.tobytes())
        h.update(labels[rows].tobytes())
    return h.hexdigest()[:16]


def node_cache_key(cfg, idx: int, tokenizer) -> str:
    import datasets
    import transformers

    fields = {k: getattr(cfg, k) for k in ("seed", "n_trainers", "n_infer_only", "dirichlet_alpha",
                                           "big_share", "max_train", "max_len")}
    fields.update(idx=int(idx), tokenizer=str(getattr(tokenizer, "name_or_path", type(tokenizer))),
                  transformers=transformers.__version__, datasets=datasets.__version__,
                  prompt=[PROMPT_PREFIX, PROMPT_SUFFIX], layout=NODE_CACHE_LAYOUT)
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:24]


def default_cache_dir() -> Path:
    return Path(os.environ.get("REFEREE_NODE_CACHE",
                               Path.home() / ".cache" / "referee" / "nodes"))


def node_datasets(cfg, idx: int, tokenizer, raw_train=None, cache_dir=None) -> dict:
    """Device ``idx``'s tokenised rows only, cached on disk.

    Same rows as ``build_devices(cfg)[idx]`` (``load_agnews`` -> ``partition`` ->
    ``split_device``) but partitions from labels first and tokenises only this device's
    val/test rows (plus train for a trainer); the official test split is not touched.
    Returns ``{"val", "test", "train" (None for inference-only), "n_train", "split_hash"}``.
    The cache lives in ``cache_dir`` (default ``$REFEREE_NODE_CACHE`` or
    ``~/.cache/referee/nodes``) under a key of the data-relevant config, the device idx,
    the tokenizer and the transformers/datasets versions.
    """
    from datasets import load_from_disk

    root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    d = root / node_cache_key(cfg, idx, tokenizer)
    trainer = idx < cfg.n_trainers
    names = ["val", "test"] + (["train"] if trainer else [])
    if (d / "meta.json").exists():
        meta = json.loads((d / "meta.json").read_text())
        out = {name: load_from_disk(str(d / name)) for name in names}
        return {"train": out.get("train"), "val": out["val"], "test": out["test"],
                "n_train": int(meta["n_train"]), "split_hash": meta["split_hash"]}

    raw = raw_train if raw_train is not None else _hf_agnews()["train"]
    pick = train_pick(cfg, len(raw))
    labels = np.asarray(raw["label"])[pick]
    parts = partition(labels, cfg.n_devices, cfg.dirichlet_alpha, cfg.big_share, cfg.seed)
    split = split_device(parts[idx], cfg.seed + idx)
    out = {name: _tokenize(raw.select(pick[split[name]].tolist()), tokenizer, cfg.max_len)
           for name in names}
    meta = {"n_train": int(len(split["train"])), "split_hash": split_hash(split, labels)}

    tmp = root / f".{d.name}.{os.getpid()}.tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for name, ds in out.items():
        ds.save_to_disk(str(tmp / name))
    (tmp / "meta.json").write_text(json.dumps(meta))
    try:
        os.replace(tmp, d)
    except OSError:  # another process cached the same node first; keep its copy
        shutil.rmtree(tmp, ignore_errors=True)
    return {"train": out.get("train"), "val": out["val"], "test": out["test"], **meta}
