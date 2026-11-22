"""Plot per-device test loss and accuracy vs round: ``python scripts/plot_curves.py <run_dir>``.

Trainers are drawn solid, inference-only devices dashed. Saves ``<run_dir>/curves.png``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main(argv=None) -> Path:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir")
    d = Path(p.parse_args(argv).run_dir)
    for name in ("config.json", "metrics.jsonl"):
        if not (d / name).exists():
            raise SystemExit(f"{d}: no {name} (not a run directory, or the run crashed before "
                             "writing it)")
    n_trainers = json.loads((d / "config.json").read_text())["n_trainers"]
    m = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines() if line.strip()]
    if not m:
        raise SystemExit(f"{d}: metrics.jsonl has no rows (the run crashed before round 0?)")
    rounds = [x["round"] for x in m]
    n_dev = len(m[0]["test_loss"])

    fig, (ax_l, ax_a) = plt.subplots(1, 2, figsize=(11, 4))
    for i in range(n_dev):
        trainer = i < n_trainers
        style = dict(linestyle="-" if trainer else "--", color=f"C{i % 10}",
                     label=f"dev {i} ({'trainer' if trainer else 'infer'})")
        ax_l.plot(rounds, [x["test_loss"][i] for x in m], **style)
        ax_a.plot(rounds, [x["test_acc"][i] for x in m], **style)
    ax_l.set(xlabel="round", ylabel="test loss", title="Per-device test loss")
    ax_a.set(xlabel="round", ylabel="test accuracy", title="Per-device test accuracy")
    ax_a.legend(fontsize=8)
    fig.tight_layout()
    out = d / "curves.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(out)
    return out


if __name__ == "__main__":
    main()
