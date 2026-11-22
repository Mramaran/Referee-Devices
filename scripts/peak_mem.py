"""Peak RSS of one trainer's local steps or one referee scoring pass, on CPU.

``python scripts/peak_mem.py {train|score}`` with the real facebook/opt-125m (fp32) and
Decision 6 sizes: max_len 128, train batch 16, scoring batch 64 over K=4 proposals.
Prints PEAK_RSS_MB=<n> and SECONDS=<s>.
"""
import os

import argparse  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MAX_LEN, TRAIN_BATCH, SCORE_BATCH, K = 128, 16, 64, 4
DEV_SEED = 200  # dev/tuning tier; never a main-experiment or pilot seed


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["train", "score"])
    p.add_argument("--steps", type=int, default=10, help="local steps in train mode")
    return p.parse_args(argv)


def _batch(torch, n: int, vocab: int) -> dict:
    return {"input_ids": torch.randint(5, vocab, (n, MAX_LEN)),
            "attention_mask": torch.ones(n, MAX_LEN, dtype=torch.long),
            "label": torch.randint(0, 4, (n,))}


def main(argv=None) -> None:
    args = parse_args(argv)
    import torch
    from transformers import AutoTokenizer

    from referee.model import MODEL_NAME, build_model, get_b, label_token_ids
    from referee.propose import train_proposal
    from referee.score import score_proposals

    torch.manual_seed(DEV_SEED)
    label_ids = label_token_ids(AutoTokenizer.from_pretrained(MODEL_NAME))
    model = build_model("fp32", "cpu", a_seed=DEV_SEED)
    vocab = model.get_input_embeddings().num_embeddings
    b0 = get_b(model)
    print(f"BASELINE_RSS_MB={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}")
    t0 = time.perf_counter()
    if args.mode == "train":
        batches = [_batch(torch, TRAIN_BATCH, vocab) for _ in range(args.steps)]
        train_proposal(model, b0, batches, args.steps, 5e-4, label_ids)
    else:
        deltas = [torch.randn_like(b0) * 1e-3 for _ in range(K)]
        score_proposals(model, b0, deltas, _batch(torch, SCORE_BATCH, vocab), label_ids)
    seconds = time.perf_counter() - t0
    print(f"PEAK_RSS_MB={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}")
    print(f"SECONDS={seconds:.2f}")


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before main() imports torch
    main()
