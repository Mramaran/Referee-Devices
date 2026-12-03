"""Figures for the main experiment: ``python scripts/plot_main.py`` (reads runs/main/).

Writes four PNGs to docs/midway/figures/ (light theme, for slides):
1. worst_loss_by_arm.png: worst-device test loss per seed for each arm, with the mean and its
   95% bootstrap interval.
2. paired_vs_B.png: per-seed difference (arm minus B) with mean and 95% bootstrap interval;
   above zero means B had the lower worst-device loss on that seed.
3. worst_loss_curve.png: worst-device test loss per round, mean over the 10 seeds.
4. proposer_share_B.png: B's mean weight on each trainer's proposal (device 0 holds 60% of the
   data), mean over all rounds and seeds.
Measure as in scripts/main_experiment.py: worst device = max over the 8 devices.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from referee.metrics import bootstrap_ci, worst_device_loss  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
B = "superquantile_referee"
ARMS = (B, "uniform", "fedavg", "referee_trainers_only", "superquantile")
LABEL = {B: "B: superquantile\nreferee", "uniform": "Uniform", "fedavg": "FedAvg",
         "referee_trainers_only": "Trainers-only\nreferee", "superquantile": "A: superquantile"}
SEEDS = tuple(range(10))
N_TRAINERS = 4
FIGURES = ("worst_loss_by_arm.png", "paired_vs_B.png", "worst_loss_curve.png", "proposer_share_B.png")

# validated categorical palette (light surface #fcfcfb), fixed order = ARMS order
COLOR = dict(zip(ARMS, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")))
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def _metrics(d: Path) -> np.ndarray:
    rows = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.strip()]
    return np.array([r["test_loss"] for r in rows], dtype=float)


def load(runs: Path) -> dict:
    """Per arm: worst-device loss per seed and mean worst-device curve over rounds; for B,
    the mean weight on each trainer's proposal."""
    worst, curve = {}, {}
    for a in ARMS:
        tl = [_metrics(Path(runs) / "main" / f"{a}_s{s}") for s in SEEDS]
        worst[a] = np.array([worst_device_loss(x, 3) for x in tl])
        curve[a] = np.mean([x.max(axis=1) for x in tl], axis=0)
    w = []
    for s in SEEDS:
        for line in (Path(runs) / "main" / f"{B}_s{s}" / "audit.jsonl").read_text().splitlines():
            rec = json.loads(line) if line.strip() else {}
            if "own_weight" in rec:
                w.append(rec["own_weight"][:N_TRAINERS])
    return {"worst": worst, "curve": curve, "share": {B: np.mean(np.array(w, dtype=float), axis=0)}}


def _fig(w=9.0, h=4.8):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, out: Path, name: str) -> Path:
    p = out / name
    fig.tight_layout()
    fig.savefig(p, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return p


def _dots_with_ci(ax, i, v, color, seed):
    x = i + np.random.default_rng(seed).uniform(-0.12, 0.12, v.size)
    ax.scatter(x, v, s=40, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    lo, hi = bootstrap_ci(v)
    m = float(v.mean())
    ax.plot([i + 0.26, i + 0.26], [lo, hi], color=INK, linewidth=2, zorder=4)
    ax.plot([i + 0.19, i + 0.33], [m, m], color=INK, linewidth=2, zorder=4)
    ax.annotate(f"{m:+.3f}" if v.min() < 0 else f"{m:.3f}", (i + 0.37, m), va="center",
                fontsize=9, color=INK)


def fig_worst_by_arm(data, out):
    fig, ax = _fig()
    for i, a in enumerate(ARMS):
        _dots_with_ci(ax, i, data["worst"][a], COLOR[a], i)
    ax.set_xticks(range(len(ARMS)), [LABEL[a] for a in ARMS], color=INK)
    ax.set_xlim(-0.5, len(ARMS) - 0.2)
    ax.set_ylabel("Worst-device test loss (lower is better)", color=INK_2)
    ax.set_title("Worst-device test loss, 10 seeds: dots = seeds, bar = mean with 95% interval",
                 loc="left", fontsize=11, color=INK)
    return _save(fig, out, FIGURES[0])


def fig_paired(data, out):
    fig, ax = _fig()
    others = [a for a in ARMS if a != B]
    ax.axhline(0, color=INK_2, linewidth=1)
    diffs = {a: data["worst"][a] - data["worst"][B] for a in others}
    for i, a in enumerate(others):
        _dots_with_ci(ax, i, diffs[a], COLOR[a], 10 + i)
    lo = min(d.min() for d in diffs.values())
    hi = max(d.max() for d in diffs.values())
    pad = 0.12 * (hi - lo)
    ax.set_ylim(lo - 2.2 * pad, hi + pad)
    for i, a in enumerate(others):
        ax.annotate(f"B lower on {int((diffs[a] > 0).sum())} of 10", (i, lo - 1.6 * pad),
                    ha="center", va="center", fontsize=9, color=INK_2)
    ax.set_xticks(range(len(others)), [LABEL[a] for a in others], color=INK)
    ax.set_xlim(-0.5, len(others) - 0.3)
    ax.set_ylabel("Arm minus B, worst-device loss\n(above 0: B lower)", color=INK_2)
    ax.set_title("B against each arm, paired by seed: dots = seeds, bar = mean with 95% interval",
                 loc="left", fontsize=11, color=INK)
    return _save(fig, out, FIGURES[1])


def fig_curve(data, out):
    fig, ax = _fig()
    for a in ARMS:
        c = data["curve"][a]
        ax.plot(range(len(c)), c, color=COLOR[a], linewidth=2, label=LABEL[a].replace("\n", " "))
    last = len(data["curve"][B]) - 1
    order = sorted(ARMS, key=lambda a: data["curve"][a][-1])
    ys = [float(data["curve"][a][-1]) for a in order]
    ymin, ymax = ax.get_ylim()
    gap = 0.045 * (ymax - ymin)          # about one 9 pt text line at this figure height
    placed = []
    for a, y in zip(order, ys):
        y = max(y, placed[-1] + gap) if placed else y
        placed.append(y)
        ax.annotate(LABEL[a].replace("\n", " "), (last + 0.6, y), va="center", fontsize=9, color=INK)
    ax.set_xlim(0, last + 10)
    ax.set_xticks(range(0, last + 1, 5))
    ax.set_xlabel("Round", color=INK_2)
    ax.set_ylabel("Worst-device test loss, mean of 10 seeds", color=INK_2)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("Worst-device test loss by round (mean over seeds 0-9)", loc="left", fontsize=11, color=INK)
    return _save(fig, out, FIGURES[2])


def fig_share(data, out):
    fig, ax = _fig(7.0, 4.4)
    s = data["share"][B]
    names = ["Device 0\n(60% of data)"] + [f"Device {i}" for i in range(1, N_TRAINERS)]
    ax.bar(range(N_TRAINERS), s, width=0.6, color=COLOR[B], zorder=3)
    for i, v in enumerate(s):
        ax.annotate(f"{v:.2f}", (i, v), xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=10, color=INK)
    ax.axhline(1 / N_TRAINERS, color=INK_2, linewidth=1, linestyle="--")
    ax.annotate("equal share (0.25)", (N_TRAINERS - 0.6, 1 / N_TRAINERS), xytext=(0, 4),
                textcoords="offset points", ha="right", fontsize=9, color=INK_2)
    ax.set_ylim(0, max(float(s.max()), 0.25) * 1.18)
    ax.set_xticks(range(N_TRAINERS), names, color=INK)
    ax.set_ylabel("Mean weight on the device's proposal", color=INK_2)
    ax.set_title("B: how much each trainer's update counts (all rounds, seeds 0-9)",
                 loc="left", fontsize=11, color=INK)
    return _save(fig, out, FIGURES[3])


def main(argv=None) -> list[Path]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--out", default=str(ROOT / "docs" / "midway" / "figures"))
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load(Path(a.runs))
    paths = [fig_worst_by_arm(data, out), fig_paired(data, out), fig_curve(data, out), fig_share(data, out)]
    for x in paths:
        print(x)
    return paths


if __name__ == "__main__":
    main()
