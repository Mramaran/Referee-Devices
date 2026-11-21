"""OPT + LoRA wrapper where only the lora_B matrices are trainable/communicated."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MODEL_NAME = "facebook/opt-125m"
LABEL_WORDS = [" World", " Sports", " Business", " Technology"]


def _seed_lora_a(model: torch.nn.Module, a_seed: int) -> None:
    """Re-initialise every lora_A weight from a local generator.

    Same distribution as PEFT's default (kaiming-uniform with a=sqrt(5), i.e.
    U(-1/sqrt(fan_in), 1/sqrt(fan_in))), drawn in sorted parameter-name order
    from a generator seeded with ``a_seed`` so it ignores the global RNG.
    """
    g = torch.Generator().manual_seed(a_seed)
    params = {n: p for n, p in model.named_parameters() if "lora_A" in n}
    with torch.no_grad():
        for name in sorted(params):
            p = params[name]
            bound = 1.0 / math.sqrt(p.shape[1])
            vals = (torch.rand(p.shape, generator=g, dtype=torch.float32) * 2 - 1) * bound
            p.copy_(vals.to(device=p.device, dtype=p.dtype))


def build_model(quant: str = "fp32", device: str = "cpu", base=None, a_seed: int = 0):
    """Build OPT-125m (or wrap ``base``) with LoRA; only lora_B requires grad."""
    from peft import LoraConfig, get_peft_model

    if quant not in ("fp32", "8bit", "4bit"):
        raise ValueError(f"unknown quant {quant!r}; expected fp32, 8bit or 4bit")
    wrapped = base is not None
    if base is None:
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        if quant in ("8bit", "4bit") and not torch.cuda.is_available():
            raise RuntimeError(
                f"quant={quant!r} requires CUDA (bitsandbytes), but "
                "torch.cuda.is_available() is False"
            )
        if quant == "fp32":
            base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
        elif quant == "8bit":
            base = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME, quantization_config=BitsAndBytesConfig(load_in_8bit=True),
                device_map={"": device})
        else:
            base = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16),
                device_map={"": device})
    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                     lora_dropout=0.0, bias="none")
    model = get_peft_model(base, cfg)
    _seed_lora_a(model, a_seed)
    for n, p in model.named_parameters():
        p.requires_grad = "lora_B" in n
    if wrapped or quant == "fp32":
        model.to(device)
    model.eval()
    return model


def _b_params(model) -> list[tuple[str, torch.nn.Parameter]]:
    return sorted(((n, p) for n, p in model.named_parameters() if "lora_B" in n),
                  key=lambda t: t[0])


def get_b(model) -> torch.Tensor:
    """Flat float32 CPU vector of all lora_B weights in sorted name order."""
    return torch.cat([p.detach().float().flatten().cpu() for _, p in _b_params(model)])


def set_b(model, vec: torch.Tensor) -> None:
    """Copy a flat vector (same layout as get_b) back into the lora_B weights."""
    params = _b_params(model)
    total = sum(p.numel() for _, p in params)
    vec = vec.detach().flatten()
    if vec.numel() != total:
        raise ValueError(f"expected vector of length {total}, got {vec.numel()}")
    i = 0
    with torch.no_grad():
        for _, p in params:
            n = p.numel()
            p.copy_(vec[i:i + n].view(p.shape).to(device=p.device, dtype=p.dtype))
            i += n


def label_token_ids(tokenizer) -> list[int]:
    return [tokenizer(w, add_special_tokens=False)["input_ids"][0] for w in LABEL_WORDS]


class _LastPositionHead(torch.nn.Module):
    """Stand-in LM head: applies ``head`` only at each row's prediction position and
    keeps only the label tokens, returning shape (n, 1, len(label_ids))."""

    def __init__(self, head, last: torch.Tensor, label_ids):
        super().__init__()
        self.head, self.last, self.label_ids = head, last, list(label_ids)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        at_last = hidden[torch.arange(hidden.shape[0], device=hidden.device), self.last]
        return self.head(at_last)[:, self.label_ids].unsqueeze(1)


def _label_logits(model, batch, label_ids) -> torch.Tensor:
    """Label-token logits at the last non-pad position, shape (n, len(label_ids)).

    The model is called as usual (so PEFT and forward hooks behave as before), but its
    LM head is swapped for one that only sees the n prediction positions, so the
    (n, seq, vocab) logits tensor is never materialised. ``get_base_model()`` unwraps
    PEFT; ``get/set_output_embeddings`` find the head (``lm_head`` for OPT).
    """
    dev = next(model.parameters()).device
    ids = batch["input_ids"].to(dev)
    mask = batch["attention_mask"].to(dev)
    last = mask.sum(-1) - 1
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = base.get_output_embeddings()
    base.set_output_embeddings(_LastPositionHead(head, last, label_ids))
    try:
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    finally:
        base.set_output_embeddings(head)
    return logits[:, 0, :].float()


def label_loss(model, batch: dict, label_ids: list[int]) -> torch.Tensor:
    """Per-example cross-entropy over the label-token logits, shape (n,), float32.

    Assumes right-padding: the prediction position is the last non-pad token,
    index ``attention_mask.sum(-1) - 1``. Other batch keys are ignored.
    """
    logits = _label_logits(model, batch, label_ids)
    target = batch["label"].to(logits.device)
    return F.cross_entropy(logits, target, reduction="none")


def label_acc(model, batch: dict, label_ids: list[int]) -> float:
    with torch.no_grad():
        logits = _label_logits(model, batch, label_ids)
        target = batch["label"].to(logits.device)
        return (logits.argmax(-1) == target).float().mean().item()
