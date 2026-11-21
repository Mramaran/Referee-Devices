import numpy as np

from referee.data import partition, split_device


def test_partition_disjoint_and_complete():
    labels = np.random.default_rng(0).integers(0, 4, 8000)
    parts = partition(labels, 8, alpha=0.5, big_share=0.6, seed=1)
    allidx = np.concatenate(parts)
    assert len(allidx) == len(set(allidx)) == 8000

def test_big_node_holds_sixty_percent():
    labels = np.random.default_rng(0).integers(0, 4, 8000)
    parts = partition(labels, 8, 0.5, 0.6, seed=1)
    assert abs(len(parts[0]) / 8000 - 0.6) < 0.01

def test_min_per_device_enforced():
    labels = np.random.default_rng(0).integers(0, 4, 8000)
    parts = partition(labels, 8, alpha=0.01, big_share=0.6, seed=3)
    assert min(len(p) for p in parts) >= 64

def test_partition_deterministic():
    labels = np.random.default_rng(0).integers(0, 4, 8000)
    a = partition(labels, 5, 0.5, 0.6, seed=7); b = partition(labels, 5, 0.5, 0.6, seed=7)
    assert all((x == y).all() for x, y in zip(a, b))

def test_split_device_disjoint():
    s = split_device(np.arange(1000), seed=0)
    assert len(set(s["train"]) | set(s["val"]) | set(s["test"])) == 1000
    assert len(s["val"]) == 150 and len(s["test"]) == 150

def test_split_device_odd_size():
    s = split_device(np.arange(101), seed=0)
    assert len(s["val"]) == 15 and len(s["test"]) == 15 and len(s["train"]) == 71
    assert len(set(s["train"]) | set(s["val"]) | set(s["test"])) == 101


class _FakeTok:
    bos_token_id = 2

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) for ch in text]}


def test_tokenize_keeps_suffix_when_truncating():
    from referee.data import PROMPT_SUFFIX, _tokenize

    ds = {"text": ["x" * 500, "hi"], "label": [1, 3]}
    out = _tokenize(ds, _FakeTok(), max_len=32)
    suffix = [ord(c) for c in PROMPT_SUFFIX]
    assert len(out[0]["input_ids"]) == 32 and out[0]["input_ids"][-len(suffix):] == suffix
    assert out[1]["input_ids"][-len(suffix):] == suffix and out[1]["label"] == 3
