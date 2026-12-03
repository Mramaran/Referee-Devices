"""Figures for the extra arms: ``python scripts/plot_extra.py`` (reads runs/extra/ and runs/main/).

Writes two PNGs to docs/midway/figures/ in the style of plot_main.py:
1. extra_worst_loss_by_arm.png: worst-device test loss per seed for the published B and FedAvg
   and the four new arms (from runs/extra/summary.json), mean with 95% bootstrap interval.
   A failed run (null) is left out of its arm's dots and mean.
2. extra_device0_share.png: device 0's mean weight on its own proposal (``own_weight`` in
   audit.jsonl) over all rounds and seeds, for the same six arms.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("_plot_main", ROOT / "scripts" / "plot_main.py")
pm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pm)

import matplotlib.pyplot as plt  # noqa: E402,F401  (Agg already selected by plot_main)

B = pm.B
LABELS = ("sb64", "vote_referee", "fedmgda", "fedprox")
ARMS = (B, "fedavg", *LABELS)
LABEL = {B: "B: superquantile\nreferee", "fedavg": "FedAvg", "sb64": "sb64",
         "vote_referee": "Vote referee", "fedmgda": "FedMGDA", "fedprox": "FedProx"}
SEEDS = tuple(range(10))
FIGURES = ("extra_worst_loss_by_arm.png", "extra_device0_share.png")
COLOR = dict(zip(ARMS, ("#2a78d6", "#1baf7a", "#eb6834", "#eda100", "#e87ba4", "#7a5cc7")))
INK, INK_2 = pm.INK, pm.INK_2


def run_dirs(runs: Path, arm: str) -> list[Path]:
    group = "main" if arm in (B, "fedavg") else "extra"
    return [Path(runs) / group / f"{arm}_s{s}" for s in SEEDS]


def device0_share(run_dirs) -> float:
    """Mean over every audited round of every run of device 0's ``own_weight``.
    Refuses unless every run contributes at least one value."""
    vals, bad = [], []
    for d in run_dirs:
        f = Path(d) / "audit.jsonl"
        n = 0
        if f.exists():
            for line in f.read_text().splitlines():
                rec = json.loads(line) if line.strip() else {}
                if "own_weight" in rec:
                    vals.append(float(rec["own_weight"][0]))
                    n += 1
        if n == 0:
            bad.append(str(d))
    if bad:
        raise SystemExit("refusing: no own_weight records (missing or empty audit.jsonl) in: " + ", ".join(bad))
    return float(np.mean(vals))


def load_worst(runs: Path) -> dict:
    s = json.loads((Path(runs) / "extra" / "summary.json").read_text())
    try:
        worst = {B: s["published"][B], "fedavg": s["published"]["fedavg"], **{l: s["worst"][l] for l in LABELS}}
    except KeyError as e:
        raise SystemExit(f"refusing: summary.json lacks {e}") from None
    return {a: np.array([x for x in worst[a] if x is not None], dtype=float) for a in ARMS}


def fig_worst(worst, out):
    fig, ax = pm._fig(10.0, 4.8)
    for i, a in enumerate(ARMS):
        if worst[a].size:
            pm._dots_with_ci(ax, i, worst[a], COLOR[a], 20 + i)
    ticks = [LABEL[a] + (f"\n(n={worst[a].size})" if worst[a].size != len(SEEDS) else "") for a in ARMS]
    ax.set_xticks(range(len(ARMS)), ticks, color=INK)
    ax.set_xlim(-0.5, len(ARMS) - 0.2)
    ax.set_ylabel("Worst-device test loss (lower is better)", color=INK_2)
    ax.set_title("Worst-device test loss, seeds 0-9: dots = seeds, bar = mean with 95% interval",
                 loc="left", fontsize=11, color=INK)
    return pm._save(fig, out, FIGURES[0])


def fig_share(shares, out):
    fig, ax = pm._fig(9.0, 4.4)
    vals = [shares[a] for a in ARMS]
    ax.bar(range(len(ARMS)), vals, width=0.6, color=[COLOR[a] for a in ARMS], zorder=3)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f}", (i, v), xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=10, color=INK)
    ax.axhline(0.25, color=INK_2, linewidth=1, linestyle="--")
    ax.annotate("equal share (0.25)", (len(ARMS) - 0.6, 0.25), xytext=(0, 4),
                textcoords="offset points", ha="right", fontsize=9, color=INK_2)
    ax.set_ylim(0, max(max(vals), 0.25) * 1.18)
    ax.set_xticks(range(len(ARMS)), [LABEL[a] for a in ARMS], color=INK)
    ax.set_ylabel("Mean weight on device 0's proposal", color=INK_2)
    ax.set_title("Device 0 (60% of the data): how much its update counts (all rounds, seeds 0-9)",
                 loc="left", fontsize=11, color=INK)
    return pm._save(fig, out, FIGURES[1])


def main(argv=None) -> list[Path]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--out", default=str(ROOT / "docs" / "midway" / "figures"))
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = Path(a.runs)
    paths = [fig_worst(load_worst(runs), out),
             fig_share({x: device0_share(run_dirs(runs, x)) for x in ARMS}, out)]
    for x in paths:
        print(x)
    return paths


if __name__ == "__main__":
    main()
