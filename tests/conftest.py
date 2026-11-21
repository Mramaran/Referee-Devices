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
