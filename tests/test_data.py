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


def _offline_bpe():
    """A small GPT-2-style byte-level BPE tokenizer trained offline (no download)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = ["Article: Stocks rally as oil prices fall\nTopic: Business",
              "Article: The team won the cup final\nTopic: Sports",
              "Article: New chip doubles battery life\nTopic: Technology"] * 50
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<pad>", "</s>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(corpus, trainer=trainer)
    return PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="</s>", pad_token="<pad>")


def test_tokenize_matches_whole_prompt_bpe():
    from referee.data import _tokenize

    bpe = _offline_bpe()
    texts = ["Stocks rally as oil prices fall", "The team won", "  odd  spacing here ", "x"]
    out = _tokenize({"text": texts, "label": [2, 1, 0, 3]}, bpe, max_len=128)
    for row, text in zip(out, texts):
        whole = [bpe.bos_token_id] + bpe("Article: " + text + "\nTopic:",
                                         add_special_tokens=False)["input_ids"]
        assert row["input_ids"] == whole
    # no stray space token between "Article:" and the body
    toks = bpe.convert_ids_to_tokens(out[0]["input_ids"])
    assert toks[1:4] == ["Article", ":", "ĠStocks"]


def test_tokenize_truncation_keeps_suffix_with_bpe():
    from referee.data import PROMPT_SUFFIX, _tokenize

    bpe = _offline_bpe()
    out = _tokenize({"text": ["Stocks rally " * 80], "label": [2]}, bpe, max_len=24)
    suffix = bpe(PROMPT_SUFFIX, add_special_tokens=False)["input_ids"]
    assert len(out[0]["input_ids"]) == 24 and out[0]["input_ids"][-len(suffix):] == suffix


def test_node_cache_layout_bumped():
    from referee.data import NODE_CACHE_LAYOUT, PROMPT_PREFIX

    assert NODE_CACHE_LAYOUT >= 2 and PROMPT_PREFIX == "Article:"


def test_token_fingerprint_sensitive_to_ids():
    from referee.data import token_fingerprint

    a = {"input_ids": [[1, 2, 3], [4]]}
    assert token_fingerprint(a) == token_fingerprint({"input_ids": [[1, 2, 3], [4]]})
    assert token_fingerprint(a) != token_fingerprint({"input_ids": [[1, 2], [3, 4]]})
    assert token_fingerprint(a, a) != token_fingerprint(a)


def test_load_agnews_without_test_keeps_train_rows():
    from datasets import Dataset, DatasetDict

    from referee.config import RunConfig
    from referee.data import load_agnews, train_labels

    rng = np.random.default_rng(3)
    raw = DatasetDict({
        "train": Dataset.from_dict({"text": [f"t{i}" for i in range(300)],
                                    "label": rng.integers(0, 4, 300).tolist()}),
        "test": Dataset.from_dict({"text": ["q"] * 40, "label": [0] * 40})})
    cfg = RunConfig(name="x", seed=200, max_train=120, max_test=10)
    a, at = load_agnews(cfg, _FakeTok(), raw=raw)
    b, bt = load_agnews(cfg, _FakeTok(), raw=raw, with_test=False)
    assert bt is None and len(at) == 10
    assert a["input_ids"] == b["input_ids"] and a["label"] == b["label"]
    assert train_labels(cfg, raw["train"]).tolist() == a["label"]
