import pytest
import torch
from transformers import OPTConfig, OPTForCausalLM

from referee.model import build_model


@pytest.fixture
def tiny_base_factory():
    def make():
        torch.manual_seed(0)
        cfg = OPTConfig(
            vocab_size=100,
            hidden_size=32,
            num_hidden_layers=2,
            ffn_dim=64,
            num_attention_heads=2,
            word_embed_proj_dim=32,
            max_position_embeddings=64,
        )
        return OPTForCausalLM(cfg)

    return make


@pytest.fixture
def tiny_model(tiny_base_factory):
    return build_model(base=tiny_base_factory())


@pytest.fixture
def label_ids():
    return [10, 11, 12, 13]


@pytest.fixture
def make_batch():
    def make(n, seed):
        g = torch.Generator().manual_seed(seed)
        return {
            "input_ids": torch.randint(0, 100, (n, 16), generator=g),
            "attention_mask": torch.ones(n, 16, dtype=torch.long),
            "label": torch.randint(0, 4, (n,), generator=g),
        }

    return make


class TinyFactory:
    """Tiny random OPT plus a learnable synthetic task (label = first token % 4)."""

    label_ids = [10, 11, 12, 13]
    pad_token_id = 1

    def __init__(self, make_base):
        self._make_base = make_base

    def model(self):
        return self._make_base()  # seeds torch with 0 inside

    def data(self, cfg):
        """(train, test) of 2000 / 400 length-16 sequences over vocab 100.

        Every token of a sequence has the same residue mod 4 as its first token, so the
        label is visible at the prediction (last) position and the tiny model learns it
        within a few rounds. Tokens are >= 4, never the pad id.
        """
        from datasets import Dataset

        g = torch.Generator().manual_seed(1234)

        def make(n):
            residue = torch.randint(0, 4, (n, 1), generator=g)
            ids = 4 * torch.randint(1, 25, (n, 16), generator=g) + residue
            return Dataset.from_dict({
                "input_ids": ids.tolist(),
                "attention_mask": [[1] * 16] * n,
                "label": (ids[:, 0] % 4).tolist(),
            })

        return make(2000), make(400)


@pytest.fixture
def tiny_factory(tiny_base_factory):
    return TinyFactory(tiny_base_factory)
