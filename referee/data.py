from __future__ import annotations

import numpy as np

PROMPT_PREFIX = "Article: "
PROMPT_SUFFIX = "\nTopic:"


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
    from datasets import load_dataset
    try:
        return load_dataset("fancyzhx/ag_news")
    except Exception:
        return load_dataset("ag_news")


def _tokenize(ds, tokenizer, max_len: int):
    from datasets import Dataset

    prefix = tokenizer(PROMPT_PREFIX, add_special_tokens=False)["input_ids"]
    suffix = tokenizer(PROMPT_SUFFIX, add_special_tokens=False)["input_ids"]
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    budget = max(max_len - len(bos) - len(prefix) - len(suffix), 1)
    ids_list, labels = [], []
    for text, label in zip(ds["text"], ds["label"]):
        body = tokenizer(text, add_special_tokens=False)["input_ids"][:budget]
        ids_list.append(bos + prefix + body + suffix)
        labels.append(int(label))
    return Dataset.from_dict({
        "input_ids": ids_list,
        "attention_mask": [[1] * len(x) for x in ids_list],
        "label": labels,
    })


def load_agnews(cfg, tokenizer):
    """Return (train, test) tokenised with prompt 'Article: {text}\\nTopic:'.
    The article body is truncated so the trailing '\\nTopic:' is always kept."""
    raw = _hf_agnews()
    rng = np.random.default_rng(cfg.seed)
    out = []
    for split, cap in (("train", cfg.max_train), ("test", cfg.max_test)):
        d = raw[split]
        n = len(d)
        pick = np.sort(rng.permutation(n)[:min(cap, n)])
        out.append(_tokenize(d.select(pick.tolist()), tokenizer, cfg.max_len))
    return out[0], out[1]
