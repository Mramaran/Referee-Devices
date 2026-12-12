"""Build the finals pitch deck: ``python docs/pitch/build_pitch_deck.py``.

Writes two files:
  docs/pitch/pitch_deck.pdf        the 15 slides shown to the judges
  docs/pitch/pitch_deck_notes.pdf  speaker script, likely questions and prep (never projected)

Every result number comes from the committed summaries (docs/midway/main_summary.json and
extra_summary.json). The big-data device's weight share, the rounds where it got zero weight and
the per-round convergence curves are computed from runs/main/ when those run folders are present
and cached in docs/pitch/deck_numbers.json, so the deck also builds on a machine without them.

Design: the "Research Lab" palette of the ui-ux-pro-max design data (institutional navy, slate,
one amber accent, serif headings). Dark slides carry the problem and the close, one full amber
slide marks the key insight, and the evidence sits on light slides. Amber always means "ours" in
the charts. IBM Plex Serif / Sans / Mono when installed (the PDF embeds them), else Liberation or
DejaVu.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MIDWAY = ROOT / "docs" / "midway"
OUT = HERE / "pitch_deck.pdf"
OUT_NOTES = HERE / "pitch_deck_notes.pdf"
CACHE = HERE / "deck_numbers.json"
SCREENSHOT = HERE / "dashboard_bank_story.png"

# palette (Research Lab row of ui-ux-pro-max colors.csv, plus a lighter amber for dark slides)
INK = "#0F172A"        # text on light, background of dark slides
NAVY = "#1E3A5F"       # primary
PAPER = "#F8FAFC"      # light slide background
PANEL = "#E9EEF5"      # muted surface
SLATE = "#475569"      # muted text on light
BORDER = "#CBD5E1"
GREY = "#94A3B8"       # the other methods in charts
GOLD = "#A16207"       # accent text on light
AMBER = "#D97706"      # "ours" in charts, the insight slide
AMBER_LT = "#FBBF24"   # accent on dark
AMBER_BG = "#FEF3C7"   # referee boxes in the architecture diagram
RED, RED_BG = "#B42318", "#FDF1F0"

THEMES = {
    "light": {"bg": PAPER, "fg": INK, "muted": SLATE, "accent": GOLD, "mark": AMBER, "rule": BORDER},
    "dark": {"bg": INK, "fg": "#F1F5F9", "muted": "#94A3B8", "accent": AMBER_LT, "mark": AMBER_LT,
             "rule": "#334155"},
    "amber": {"bg": AMBER, "fg": INK, "muted": "#451A03", "accent": INK, "mark": INK, "rule": "#B45309"},
}

W, H = 13.333, 7.5  # inches, 16:9
N_SLIDES = 15
FOOTER = "REFEREE DEVICES  ·  EMBER SYNDICATE  ·  PERCEPTRON 2026"

ARM_LABEL = {
    "superquantile_referee": "Ours (B)",
    "uniform": "Uniform mixing",
    "fedavg": "FedAvg",
    "referee_trainers_only": "Ours without\nweak devices",
    "superquantile": "Superquantile\n(textbook)",
}


def _font(*preferred: str) -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in (*preferred, "Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"):
        if name in names:
            return name
    return "sans-serif"


SANS = _font("IBM Plex Sans")
SERIF = _font("IBM Plex Serif", "Liberation Serif", "DejaVu Serif")
MONO = _font("IBM Plex Mono", "Liberation Mono", "DejaVu Sans Mono")

# no hinting and a high measuring resolution, so measured word widths match the PDF
plt.rcParams.update({"font.family": SANS, "pdf.fonttype": 42, "text.hinting": "none",
                     "text.hinting_factor": 1, "figure.dpi": 300})


# ---------------------------------------------------------------- numbers

def load_numbers() -> dict:
    main = json.loads((MIDWAY / "main_summary.json").read_text())
    extra = json.loads((MIDWAY / "extra_summary.json").read_text())
    for key, val in (("main wins", main.get("wins")), ("extra b_vs", extra.get("b_vs"))):
        if not val:
            sys.exit(f"summary field {key!r} is missing or empty")
    return {"main": main, "extra": extra, **run_numbers()}


def _audit_rounds(d: Path) -> list[dict]:
    rec: dict[int, dict] = {}
    for line in (d / "audit.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rec.setdefault(r["round"], {}).update(r)
    return [rec[k] for k in sorted(rec)]


def run_numbers() -> dict:
    """From runs/main/ (5 methods x 10 seeds), else from the cache:

    share   mean weight on device 0's (60% of the data) update, over all rounds then the 10 seeds
    zero    for ours: rounds where device 0's weight was 0, out of all rounds of the 10 seeds
    curves  per method and round, mean over the 10 seeds of the worst-device test loss and of the
            mean test accuracy over devices (round 0 is the starting model)
    """
    runs = ROOT / "runs" / "main"
    arms = list(ARM_LABEL)
    keys = ("big_device_share", "big_device_zero_rounds", "curves", "devices_improved")
    if all(len(list(runs.glob(f"{a}_s*"))) == 10 for a in arms):
        share, curves, zero, total, better, runs_n = {}, {}, 0, 0, 0, 0
        for a in arms:
            per_seed, worst, acc = [], [], []
            for d in sorted(runs.glob(f"{a}_s*")):
                w = [r["own_weight"][0] for r in _audit_rounds(d)
                     if r.get("own_weight") and r["own_weight"][0] is not None]
                if not w:
                    sys.exit(f"{d}: no own_weight in audit.jsonl")
                per_seed.append(sum(w) / len(w))
                if a == "superquantile_referee":
                    zero += sum(x < 1e-9 for x in w)
                    total += len(w)
                rows = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.strip()]
                if a == "superquantile_referee":
                    first, final = rows[0]["test_loss"], rows[-1]["test_loss"]
                    better += sum(f < s0 for s0, f in zip(first, final))
                    runs_n += len(first)
                worst.append([max(r["test_loss"]) for r in rows])
                acc.append([sum(r["test_acc"]) / len(r["test_acc"]) for r in rows])
            if len({len(x) for x in worst}) != 1:
                sys.exit(f"{a}: runs have different numbers of rounds")
            share[a] = sum(per_seed) / len(per_seed)
            curves[a] = {"worst": [mean(col) for col in zip(*worst)], "acc": [mean(col) for col in zip(*acc)]}
        out = {"big_device_share": share, "big_device_zero_rounds": {"zero": zero, "rounds": total},
               "curves": curves, "devices_improved": {"n": better, "of": runs_n},
               "source": "runs/main/<arm>_s<seed>/: audit.jsonl own_weight[0] (share: mean over rounds, then "
                         "seeds; zero: rounds of ours with weight 0); metrics.jsonl (curves: worst = max test_loss "
                         "over devices, acc = mean test_acc over devices, each averaged over seeds 0-9 per round; "
                         "devices_improved: device-runs of ours whose final test loss is below round 0's)"}
        CACHE.write_text(json.dumps(out, indent=2) + "\n")
    elif CACHE.exists():
        out = json.loads(CACHE.read_text())
        missing = [k for k in keys if k not in out]
        if missing:
            sys.exit(f"{CACHE} lacks {missing}; rebuild once on a machine with runs/main/")
    else:
        sys.exit("need runs/main/ (5 methods x 10 seeds) or docs/pitch/deck_numbers.json")
    return {"share": out["big_device_share"], "zero": out["big_device_zero_rounds"], "curves": out["curves"],
            "improved": out["devices_improved"]}


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


# ---------------------------------------------------------------- layout helpers

class Slide:
    """One page; coordinates in inches from the top-left corner."""

    def __init__(self, pdf: PdfPages, number: int | None, theme: str = "light"):
        self.pdf, self.number, self.t = pdf, number, THEMES[theme]
        self.fig = plt.figure(figsize=(W, H), facecolor=self.t["bg"])
        self.r = self.fig.canvas.get_renderer()
        self._w: dict = {}

    @staticmethod
    def fx(x):
        return x / W

    @staticmethod
    def fy(y):
        return 1 - y / H

    def text(self, x, y, s, size=14, color=None, weight="normal", ha="left", va="top", style="normal",
             family=None):
        return self.fig.text(self.fx(x), self.fy(y), s, fontsize=size, color=color or self.t["fg"],
                             fontweight=weight, ha=ha, va=va, fontstyle=style, family=family or SANS)

    def width(self, s, size, weight="normal", family=None) -> float:
        """Advance width of ``s`` in inches, side bearings included (measured between two bars)."""
        key = (s, size, weight, family)
        if key not in self._w:
            def ext(txt):
                t = self.fig.text(0, 0, txt, fontsize=size, fontweight=weight, family=family or SANS)
                w = t.get_window_extent(self.r).width / self.fig.dpi
                t.remove()
                return w
            self._w[key] = ext("|" + s + "|") - ext("||")
        return self._w[key]

    def rich(self, x, y, segments, width, size=14, color=None, leading=1.38, family=None, bold_color=None,
             bold_weight="bold") -> float:
        """Flow [(text, bold), ...] inside ``width``; returns the y just below the last line."""
        space = self.width(" ", size, family=family)
        cx, line, prev_ends_space = x, 0, True
        for text, bold in segments:
            weight = bold_weight if bold else "normal"
            col = (bold_color or color) if bold else color
            for i, word in enumerate(text.split(" ")):
                if not word:
                    continue
                # glue to the previous segment only when neither side has a space ("quietly" + ".")
                if i == 0 and cx > x and not prev_ends_space:
                    cx -= space
                ww = self.width(word, size, weight, family)
                if cx > x and cx + ww > x + width:
                    line += 1
                    cx = x
                self.text(cx, y + line * size / 72 * leading, word, size=size, color=col, weight=weight,
                          family=family)
                cx += ww + space
            prev_ends_space = text.endswith(" ")
        return y + (line + 1) * size / 72 * leading

    def bullets(self, x, y, items, width, size=15, gap=0.16, color=None, bold_color=None):
        side = size / 72 * 0.3
        for segs in items:
            if isinstance(segs, str):
                segs = [(segs, False)]
            self.rect(x, y + size / 72 * 0.62 - side / 2, side, side, self.t["mark"])
            y = self.rich(x + 0.32, y, segs, width - 0.32, size=size, color=color, bold_color=bold_color) + gap
        return y

    def rect(self, x, y, w, h, color, edge=None, zorder=1, lw=1):
        self.fig.patches.append(Rectangle((self.fx(x), self.fy(y + h)), w / W, h / H,
                                          transform=self.fig.transFigure, facecolor=color,
                                          edgecolor=edge or "none", linewidth=lw, zorder=zorder))

    def dot(self, cx, cy, d, face, edge=None, lw=1.6, zorder=3):
        self.fig.patches.append(Ellipse((self.fx(cx), self.fy(cy)), d / W, d / H, transform=self.fig.transFigure,
                                        facecolor=face, edgecolor=edge or face, linewidth=lw, zorder=zorder))

    def arrow(self, x1, y1, x2, y2, color=SLATE, lw=1.8):
        self.fig.patches.append(FancyArrowPatch((self.fx(x1), self.fy(y1)), (self.fx(x2), self.fy(y2)),
                                                transform=self.fig.transFigure, arrowstyle="-|>",
                                                mutation_scale=16, color=color, linewidth=lw, zorder=4,
                                                shrinkA=0, shrinkB=0))

    def axes(self, x, y, w, h):
        return self.fig.add_axes([self.fx(x), self.fy(y + h), w / W, h / H])

    def header(self, kicker, title, size=30):
        self.rect(0.7, 0.47, 0.32, 0.045, self.t["accent"])
        label = f"{self.number:02d}   {kicker.upper()}" if self.number else kicker.upper()
        self.text(1.14, 0.38, label, size=10.5, color=self.t["accent"], family=MONO)
        self.text(0.7, 0.78, title, size=size, weight="semibold", family=SERIF)

    def save(self):
        if self.number is not None:
            self.text(0.7, H - 0.42, FOOTER, size=7.5, color=self.t["muted"], family=MONO)
            self.text(W - 0.7, H - 0.42, f"{self.number:02d} / {N_SLIDES:02d}", size=7.5, color=self.t["muted"],
                      ha="right", family=MONO)
        self.pdf.savefig(self.fig, facecolor=self.t["bg"])
        plt.close(self.fig)


def style_axes(ax, bg=PAPER):
    ax.set_facecolor(bg)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BORDER)
    ax.tick_params(colors=SLATE, labelsize=11, length=0, pad=8)
    ax.yaxis.grid(True, color="#E2E8F0", linewidth=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- slides

def s_title(pdf):
    s = Slide(pdf, None, "dark")
    t = s.t
    s.text(0.9, 1.35, "PERCEPTRON HACKATHON 2026  ·  FINALS", size=11, color=AMBER_LT, family=MONO)
    s.text(0.9, 1.95, "Referee Devices", size=56, weight="semibold", family=SERIF)
    s.text(0.9, 3.2, "Devices too weak to train can still judge.", size=22, color="#CBD5E1")
    s.rect(0.9, 4.05, 0.9, 0.06, AMBER_LT)
    for i, line in enumerate(["Team Ember Syndicate  ·  TM-23743020186",
                              "Theme 1, Problem 1: Cheap fine-tuning across weak, scattered devices",
                              "Perceptron Hackathon 2026  ·  Techfest, IIT Bombay"]):
        s.text(0.9, 4.6 + i * 0.38, line, size=12.5, color=t["muted"])
    # the setup in one picture: 4 devices train, 4 only judge
    x0, step, d = 9.05, 1.0, 0.56
    s.text(x0 - d / 2, 1.95, "TRAIN AND JUDGE", size=9.5, color=t["muted"], family=MONO)
    s.text(x0 - d / 2, 3.35, "JUDGE ONLY", size=9.5, color=t["muted"], family=MONO)
    for j in range(4):
        s.dot(x0 + j * step, 2.7, d, AMBER_LT)
        s.dot(x0 + j * step, 4.1, d, INK, edge="#94A3B8", lw=2.2)
    s.text(x0 - d / 2, 4.75, "Every device scores every update.", size=12, color=t["muted"])
    s.save()


def s_problem(pdf):
    s = Slide(pdf, 2, "dark")
    s.header("The problem", "One model, many devices, unequal voices")
    s.bullets(0.8, 1.9, [
        "We want to fine-tune one shared AI model on many scattered devices: branch PCs, old laptops, "
        "edge boxes. Each keeps its own data.",
        [("Most of them are too weak to train.", True),
         (" Normal federated learning only listens to devices that can train.", False)],
        [("The data-rich device wins.", True),
         (" FedAvg averages by data size, so the model fits the biggest device.", False)],
        [("Average accuracy looks fine and hides", False), (" who the model is failing", True), (".", False)],
    ], width=11.5, size=20, gap=0.3, color="#CBD5E1", bold_color=s.t["fg"])
    s.rect(0.8, 5.75, 11.7, 0.012, s.t["rule"])
    s.rich(0.8, 5.95, [("Our test setup: ", False), ("8 devices, 4 cannot train, one holds 60% of the data.", True)],
           11.7, size=18, color=AMBER_LT, bold_color=AMBER_LT)
    s.save()


def s_insight(pdf):
    s = Slide(pdf, 3, "amber")
    s.header("Key insight", "Training is expensive. Judging is cheap.")
    for x, tag, head, body in ((0.8, "EXPENSIVE", "Training an update",
                                "Backpropagation, optimiser state, full-precision weights. Needs a capable device."),
                               (7.0, "CHEAP", "Judging an update",
                                "A few forward passes on local data with a 4-bit copy of the model. "
                                "Any device that can run the model can do it.")):
        s.text(x, 2.0, tag, size=10.5, color=s.t["muted"], family=MONO)
        s.text(x, 2.32, head, size=22, weight="semibold", family=SERIF)
        s.rich(x, 2.98, [(body, False)], 5.3, size=15)
    s.rect(6.55, 2.0, 0.025, 1.95, s.t["rule"])
    s.rect(0.8, 4.55, 11.7, 0.035, INK)
    for i, line in enumerate(("So let the weak devices judge", "the updates the strong devices propose.")):
        s.text(0.8, 4.9 + i * 0.52, line, size=28, weight="semibold", family=SERIF)
    s.save()


def s_architecture(pdf):
    """Who talks to whom and what travels, one round."""
    s = Slide(pdf, 4)
    s.header("How it works", "One round: who sends what")
    bw, gap, x0 = 1.5, 0.15, 0.8
    span = 4 * bw + 3 * gap
    # trainers (top row)
    s.text(x0, 1.52, "4 TRAINERS  ·  TRAIN AND JUDGE", size=9.5, color=SLATE, family=MONO)
    for j in range(4):
        x = x0 + j * (bw + gap)
        s.rect(x, 1.78, bw, 0.72, "#FFFFFF", edge=INK if j == 0 else BORDER, lw=1.4 if j == 0 else 1)
        s.text(x + bw / 2, 1.9, f"Trainer {j + 1}", size=12.5, weight="bold", ha="center")
        s.text(x + bw / 2, 2.2, "60% of data" if j == 0 else "own data", size=10, color=GOLD if j == 0 else SLATE,
               ha="center")
    # server (middle)
    sx, sw, sy, sh = x0 + 1.05, span - 2.1, 3.5, 0.95
    s.rect(sx, sy, sw, sh, INK)
    s.text(sx + sw / 2, sy + 0.17, "Server", size=15, weight="bold", color="#F1F5F9", ha="center")
    s.text(sx + sw / 2, sy + 0.52, "rescale  ·  worst-off mix  ·  audit log", size=10.5, color=AMBER_LT,
           ha="center", family=MONO)
    # referees (bottom row): the row label sits inside the boxes so no arrow crosses it
    ry = 5.45
    for j in range(4):
        x = x0 + j * (bw + gap)
        s.rect(x, ry, bw, 0.72, AMBER_BG, edge=AMBER)
        s.text(x + bw / 2, ry + 0.12, f"Referee {j + 1}", size=12.5, weight="bold", ha="center")
        s.text(x + bw / 2, ry + 0.42, "4-bit, judge only", size=10, color=GOLD, ha="center")
    # arrows: trainers <-> server
    up_x, dn_x = sx + 0.55, sx + sw - 0.55
    s.arrow(dn_x, 2.55, dn_x, sy - 0.05, INK)
    s.text(dn_x + 0.12, 2.82, "2  update", size=10.5, color=INK, weight="bold")
    s.arrow(up_x, sy - 0.05, up_x, 2.55, GOLD)
    s.text(up_x - 0.12, 2.82, "1  adapter", size=10.5, color=GOLD, weight="bold", ha="right")
    s.text(up_x - 0.12, 3.06, "3  all updates", size=10.5, color=GOLD, weight="bold", ha="right")
    # arrows: server <-> referees
    s.arrow(up_x, sy + sh + 0.05, up_x, ry - 0.05, GOLD)
    s.text(up_x - 0.12, 4.68, "1  adapter", size=10.5, color=GOLD, weight="bold", ha="right")
    s.text(up_x - 0.12, 4.92, "3  all updates", size=10.5, color=GOLD, weight="bold", ha="right")
    s.arrow(dn_x, ry - 0.05, dn_x, sy + sh + 0.05, INK)
    s.text(dn_x + 0.12, 4.8, "4  scores", size=10.5, color=INK, weight="bold")
    s.text(dn_x + 0.12, 2.82 + 0.24, "4  scores", size=10.5, color=INK, weight="bold")
    # the steps, with what travels
    rx, rw = 7.75, 4.9
    steps = [
        ("1  Send", "The server sends the current LoRA adapter: a few small matrices, not the model."),
        ("2  Propose", "Trainers fine-tune the adapter on their own data and send it back."),
        ("3  Judge", "Every device gets all the updates and replies with one number per update: how much it "
                     "lowers its own loss, with an error bar."),
        ("4  Mix", "The server weights the updates to help the worst-off quarter of devices, applies the mix "
                   "and logs every weight."),
    ]
    y = 1.6
    for head, body in steps:
        s.text(rx, y, head, size=14, weight="bold", color=GOLD)
        y = s.rich(rx, y + 0.3, [(body, False)], rw, size=12.5, color=SLATE, leading=1.32) + 0.17
    s.rect(rx, y + 0.02, rw, 0.012, BORDER)
    s.rich(rx, y + 0.17, [("Raw data never leaves a device. ", True),
                          ("A device that misses a round gets weight 0 and the others carry on.", False)],
           rw, size=12, leading=1.32)
    # honesty strip
    s.rect(0.7, 6.42, 11.95, 0.46, PANEL)
    end = s.rich(0.88, 6.52, [("Built on Flower 1.44 for separate machines", True),
                              (" (one server, one client per device). ", False),
                              ("Runs shown here: simulated on one GPU", True),
                              (", same round code.", False)], 11.6, size=11.5, color=SLATE, bold_color=INK)
    if end > 6.88:
        sys.exit("slide 4: the Flower strip wraps; shorten it")
    s.save()


def s_built(pdf):
    s = Slide(pdf, 5)
    s.header("Working system", "What we built, and why it is cheap")
    s.bullets(0.8, 1.8, [
        [("OPT-125M + LoRA (PEFT) on Flower. ", True),
         ("Only LoRA's B matrix trains; A is frozen and shared, so mixing B mixes the weight change exactly.",
          False)],
        [("Referees never train: ", True), ("a 4-bit copy of the model and forward passes only.", False)],
        [("Heterogeneous on purpose: ", True),
         ("AG News with an uneven (Dirichlet) split, one device with 60% of the data, trainers with "
          "different step budgets (20 vs 10 local steps), 4 devices that cannot train.", False)],
        [("Dropout-safe: ", True), ("a missing device's scores are filled with the worst score any present device "
                                    "gave, so an absence never makes an update look better.", False)],
        [("9 methods in one harness, ", True),
         ("so every comparison runs on the same data, seeds and code.", False)],
        [("Reproducible: ", True), ("every run records its commit, machine and package versions; every number in "
                                    "this deck rebuilds from the run folders.", False)],
        [("Live dashboard ", True), ("that follows a run round by round.", False)],
    ], width=11.8, size=15.5, gap=0.17)
    s.save()


def s_novelty(pdf):
    s = Slide(pdf, 6)
    s.header("What is new", "No existing method does all four")
    cols = ["Devices that cannot\ntrain take part", "Weights from benefit\nmeasured on devices' data",
            "Protects the\nworst-off device", "One shared\nmodel"]
    rows = [
        ("FedAvg / FedProx", ["No", "No (data size)", "No", "Yes"]),
        ("FedMGDA+", ["No", "No (gradients)", "Partly", "Yes"]),
        ("Superquantile FL", ["No", "No (own loss)", "Yes", "Yes"]),
        ("FedFomo", ["No", "Yes", "No", "No (per device)"]),
        ("Zeno++", ["No", "Partly (server data)", "No", "Yes"]),
        ("BaFFLe", ["No", "Partly (accept/reject)", "No", "Yes"]),
        ("Ours: Referee Devices", ["Yes", "Yes", "Yes", "Yes"]),
    ]
    cx = [4.05, 6.35, 8.85, 10.95]
    for x, head in zip(cx, cols):
        for i, part in enumerate(head.split("\n")):
            s.text(x, 1.62 + i * 0.22, part, size=10, color=SLATE, family=MONO)
    for i, (name, vals) in enumerate(rows):
        y = 2.35 + i * 0.52
        ours = i == len(rows) - 1
        if ours:
            s.rect(0.65, y - 0.12, 12.05, 0.5, PANEL, zorder=0)
            s.rect(0.65, y - 0.12, 0.06, 0.5, AMBER)
        else:
            s.rect(0.65, y - 0.13, 12.05, 0.01, BORDER, zorder=0)
        s.text(0.85, y, name, size=14, weight="bold" if ours else "normal", color=GOLD if ours else INK)
        for x, v in zip(cx, vals):
            col = GOLD if v.startswith("Yes") else (SLATE if v.startswith("Partly") else GREY)
            s.text(x, y + 0.02, v, size=12.5, color=col, weight="bold" if v.startswith("Yes") else "normal")
    s.rich(0.85, 6.25, [("Each row as its paper describes it. Our novelty is the combination: devices that cannot "
                         "train judge every update on their own data, and those scores drive a worst-off objective.",
                         False)], 11.8, size=11.5, color=SLATE)
    s.save()


def s_rigour(pdf):
    s = Slide(pdf, 7)
    s.header("Rigour", "We tested our first idea, and it failed")
    stages = [
        ("ROUND 1", [("Round 1 plan: a referee program that may also ", False), ("refuse", True),
                     (" an update. We fixed a pass rule in advance: win 4 of 5 pilot seeds.", False)], None),
        ("PILOT", [("Pilot result: beat uniform on ", False), ("0 of 5", True),
                   (" seeds. The judges refused almost every update, so the model stopped learning.", False)], RED),
        ("SWITCH", [("We switched to the fallback ", False), ("declared in Round 1", True),
                    (": superquantile aggregation.", False)], None),
        ("BAKE-OFF", [("A bake-off on separate seeds, with a selection rule written before the runs, chose ", False),
                      ("superquantile + referees", True), (" (method B).", False)], None),
        ("MAIN", [("Main experiment on 10 fresh seeds. Development, pilot and main seeds never overlap.", False)],
         AMBER),
    ]
    size, line_x, y = 17, 2.35, 1.95
    centres = []
    for label, segs, col in stages:
        cy = y + size / 72 * 0.62
        centres.append(cy)
        s.text(2.0, cy, label, size=10.5, color=SLATE, family=MONO, ha="right", va="center")
        s.dot(line_x, cy, 0.17, col or PAPER, edge=col or SLATE, lw=1.8)
        y = s.rich(2.75, y, segs, 9.9, size=size, bold_color=RED if col == RED else None) + 0.3
    s.rect(line_x - 0.01, centres[0], 0.02, centres[-1] - centres[0], BORDER, zorder=0)
    s.save()


def s_converge(pdf, n):
    curves = n["curves"]
    s = Slide(pdf, 8)
    s.header("Minimum viable result", "The shared model converges despite the heterogeneity")
    order = ["superquantile", "referee_trainers_only", "uniform", "fedavg", "superquantile_referee"]
    ax = s.axes(1.05, 1.75, 7.2, 4.45)
    style_axes(ax)
    for a in order:
        ys = curves[a]["worst"]
        ours, fa = a == "superquantile_referee", a == "fedavg"
        ax.plot(range(len(ys)), ys, color=AMBER if ours else (INK if fa else GREY),
                linewidth=3 if ours else (2 if fa else 1.3), linestyle="--" if fa else "-",
                label=ARM_LABEL[a].replace("\n", " "), zorder=4 if ours else 3)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], frameon=False, fontsize=10.5, loc="upper right", labelcolor=SLATE)
    ax.set_xlabel("round", color=SLATE, fontsize=11)
    ax.set_ylabel("worst-device test loss (lower is better)\nmean of 10 seeds", color=SLATE, fontsize=11)
    ax.set_xlim(0, len(curves["fedavg"]["worst"]) - 1)
    b, f = curves["superquantile_referee"], curves["fedavg"]
    last = len(b["worst"]) - 1
    x0 = 8.8
    y = s.bullets(x0, 1.9, [
        [("Worst-off device: ", False), (f"{b['worst'][0]:.2f} → {b['worst'][last]:.2f}", True),
         (f" test loss over {last} rounds (FedAvg {f['worst'][last]:.2f}).", False)],
        [("Mean accuracy: ", False), (f"{100 * b['acc'][0]:.0f}% → {100 * b['acc'][last]:.1f}%", True),
         (f" (FedAvg {100 * f['acc'][last]:.1f}%).", False)],
        [("Uneven data, uneven compute, 4 devices that cannot train: ", False),
         (f"{n['improved']['n']} of {n['improved']['of']} device-runs", True), (" end with lower loss.", False)],
        [("Every round applied an update in all 20 superquantile runs: ", False), ("no stalls.", True)],
    ], width=3.95, size=13.5, gap=0.2)
    s.rich(x0, y + 0.1, [(f"Values at round {last}, mean over seeds 0-9. The next slide's measure averages the "
                          "last 3 rounds per seed.", False)], 3.95, size=10.5, color=SLATE)
    s.save()


def s_main_result(pdf, n):
    m = n["main"]
    s = Slide(pdf, 9)
    s.header("Headline result", "Main result: 10 seeds x 5 methods")
    order = ["superquantile_referee", "fedavg", "uniform", "referee_trainers_only", "superquantile"]
    ax = s.axes(1.05, 1.75, 7.2, 4.5)
    style_axes(ax)
    for i, a in enumerate(order):
        ys = m["worst"][a]
        ours = a == "superquantile_referee"
        ax.scatter([i + (k - 4.5) * 0.035 for k in range(len(ys))], ys, s=24, color=AMBER if ours else GREY,
                   alpha=0.7 if ours else 0.6, zorder=3, linewidths=0)
        mu = mean(ys)
        ax.plot([i - 0.28, i + 0.28], [mu, mu], color=GOLD if ours else INK, linewidth=3, zorder=4)
        ax.text(i + 0.32, mu, f"{mu:.3f}", va="center", fontsize=10.5, color=GOLD if ours else INK,
                fontweight="bold", family=MONO)
    ax.set_xticks(range(len(order)), [ARM_LABEL[a] for a in order], fontsize=11)
    ax.get_xticklabels()[0].set_color(GOLD)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.set_xlim(-0.5, len(order) - 0.3)
    ax.set_ylabel("worst-device test loss (lower is better)", color=SLATE, fontsize=11)
    acc = {a: 100 * mean(m["accuracy"][a]) for a in order}
    x0 = 8.8
    y = s.rich(x0, 1.8, [("Dots are seeds, bars are means. Measure: the highest test loss of the 8 devices, "
                          "averaged over the last 3 of 30 rounds.", False)], 3.9, size=11.5, color=SLATE)
    y = s.rich(x0, y + 0.2, [("Accuracy (mean over devices): ", False),
                             (f"ours {acc['superquantile_referee']:.1f}%, FedAvg {acc['fedavg']:.1f}%", True),
                             (f" ({m['accuracy_gap_vs_fedavg_points']:+.2f} points).", False)], 3.9, size=13)
    y = s.rich(x0, y + 0.15, [("Lowest mean worst-device loss: ", False), ("FedAvg", True),
                              (f" ({mean(m['worst']['fedavg']):.3f} vs ours "
                               f"{mean(m['worst']['superquantile_referee']):.3f}).", False)], 3.9, size=13)
    s.rect(x0, y + 0.25, 3.9, 1.85, RED_BG)
    s.rect(x0, y + 0.25, 0.06, 1.85, RED, zorder=2)
    s.text(x0 + 0.25, y + 0.43, "Round 1 claim, honestly", size=13, color=RED, weight="bold")
    s.rich(x0 + 0.25, y + 0.78,
           [("Lower than uniform and than ours-without-weak-devices on at least 9 of 10 seeds: ", False),
            ("not met", True),
            (f" ({m['wins']['uniform']} and {m['wins']['referee_trainers_only']} of 10). "
             "Accuracy within 1 point of FedAvg: ", False), ("met", True), (".", False)], 3.5, size=12)
    s.save()


def s_paired(pdf, n):
    m, e = n["main"], n["extra"]
    b = e["b_vs"]
    rows = [
        ("Superquantile, trainers' own losses only", m["wins"]["superquantile"],
         m["mean_reduction"]["superquantile"], m["bootstrap_ci_95"]["superquantile"]),
        ("Judges may only accept or reject", b["vote_referee"]["wins"],
         b["vote_referee"]["mean_diff"], b["vote_referee"]["ci_95"]),
        ("FedMGDA (simple, on trainer updates)", b["fedmgda"]["wins"], b["fedmgda"]["mean_diff"], b["fedmgda"]["ci_95"]),
        ("Ours without the weak devices' scores", m["wins"]["referee_trainers_only"],
         m["mean_reduction"]["referee_trainers_only"], m["bootstrap_ci_95"]["referee_trainers_only"]),
        ("Uniform mixing", m["wins"]["uniform"], m["mean_reduction"]["uniform"], m["bootstrap_ci_95"]["uniform"]),
        ("Ours, smaller scoring batch (64)", b["sb64"]["wins"], b["sb64"]["mean_diff"], b["sb64"]["ci_95"]),
        (f"FedProx (mu = {e['chosen_mu']})", b["fedprox"]["wins"], b["fedprox"]["mean_diff"], b["fedprox"]["ci_95"]),
        ("FedAvg", m["wins"]["fedavg"], m["mean_reduction"]["fedavg"], m["bootstrap_ci_95"]["fedavg"]),
    ]
    s = Slide(pdf, 10)
    s.header("What the 10 seeds show", "The weak devices' votes make superquantile better")
    for x, head in ((0.8, "OURS COMPARED WITH"), (6.4, "SEEDS WHERE OURS\nIS LOWER"),
                    (8.6, "MEAN DIFFERENCE\nIN WORST LOSS"), (10.6, "95% INTERVAL")):
        s.text(x, 1.7, head, size=9.5, color=SLATE, family=MONO)
    for i, (name, wins, diff, ci) in enumerate(rows):
        y = 2.45 + i * 0.47
        hl = i == 0
        if hl:
            s.rect(0.65, y - 0.1, 12.05, 0.44, PANEL, zorder=0)
            s.rect(0.65, y - 0.1, 0.06, 0.44, AMBER)
        else:
            s.rect(0.65, y - 0.11, 12.05, 0.01, BORDER, zorder=0)
        weight = "bold" if hl else "normal"
        s.text(0.8, y, name, size=13, weight=weight)
        s.text(6.4, y, f"{wins} of 10", size=12.5, weight=weight, family=MONO)
        s.text(8.6, y, f"{diff:+.3f}", size=12.5, weight=weight, color=GOLD if diff > 0 else RED, family=MONO)
        lo = f"{ci[0]:+.4f}" if abs(ci[0]) < 0.001 else f"{ci[0]:+.3f}"  # do not print a positive bound as +0.000
        s.text(10.6, y, f"{lo} to {ci[1]:+.3f}", size=12.5, weight=weight, family=MONO)
    s.rich(0.8, 6.3, [("Positive = ours lower. Adding the weak devices' scores to superquantile is the one "
                       "comparison whose interval sits above zero, just. Intervals are descriptive and not "
                       "corrected for 8 comparisons. FedAvg and FedProx remain strong baselines.", False)],
           11.8, size=11.5, color=SLATE)
    s.save()


def s_audit(pdf, n):
    share, zero = n["share"], n["zero"]
    order = ["superquantile_referee", "fedavg", "superquantile", "uniform", "referee_trainers_only"]
    s = Slide(pdf, 11)
    s.header("Audit log", "The 60% device earns its weight, in the open")
    ax = s.axes(1.15, 1.75, 6.4, 4.5)
    style_axes(ax)
    vals = [100 * share[a] for a in order]
    ax.bar(range(len(order)), vals, color=[AMBER if a == "superquantile_referee" else GREY for a in order],
           width=0.62, zorder=3)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=12, fontweight="bold", family=MONO,
                color=GOLD if i == 0 else INK)
    ax.axhline(25, color=SLATE, linestyle=(0, (4, 3)), linewidth=1)
    ax.text(len(order) - 0.55, 26.5, "equal share 25%", fontsize=10, color=SLATE, ha="right")
    ax.set_xticks(range(len(order)), [ARM_LABEL[a] for a in order], fontsize=10.5)
    ax.get_xticklabels()[0].set_color(GOLD)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.set_ylim(0, 100)
    ax.set_ylabel("weight on the 60% device's update\n(mean over rounds and 10 seeds)", color=SLATE, fontsize=11)
    s.bullets(8.1, 1.95, [
        [("Under our method the 60% device gets ", False),
         (f"{100 * share['superquantile_referee']:.0f}%", True),
         (f" of the weight, about as much as under FedAvg ({100 * share['fedavg']:.0f}%).", False)],
        [("The difference is why: ", False), ("the other devices measured that its update helps them", True),
         (", the worst-off first. When it does not, its weight drops: it was ", False),
         (f"0 in {zero['zero']} of {zero['rounds']} rounds", True), (".", False)],
        [("Every round's weights and votes are in the audit log and on the dashboard: it cannot "
          "dominate ", False), ("quietly", True), (".", False)],
    ], width=4.5, size=14, gap=0.24)
    s.save()


def s_demo(pdf):
    s = Slide(pdf, 12)
    s.header("Live demo", "One bank, eight branches")
    if SCREENSHOT.exists():
        ax = s.axes(6.55, 1.7, 6.1, 3.81)
        ax.imshow(plt.imread(SCREENSHOT))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(BORDER)
        s.text(6.55, 5.62, "Guided demo, beat 2, in bank story mode: the last round of the recorded run.",
               size=9.5, color=SLATE, style="italic")
        s.text(6.55, 5.82, "AG News stands in for customer messages.", size=9.5, color=SLATE, style="italic")
    s.bullets(0.8, 1.85, [
        [("Guided demo in six beats", True), (" on a recorded 15-round run, so the story does not "
                                               "depend on a live GPU.", False)],
        [("Point at the score table:", True), (" four branches that cannot train vote on every update; "
                                               "harmful ones get 0%.", False)],
        [("Watch the worst-served branch", True), (" (red card) and its curve come down.", False)],
        [("Dropout:", True), (" a regional hub is offline for rounds 6-9; its update is missing, the "
                             "others carry on, and it rejoins.", False)],
        [("Evidence and live:", True), (" the 10-seed results from the same files as these slides; a new "
                                        "run on the GPU can be followed live (about 40 s per round).", False)],
    ], width=5.4, size=14, gap=0.22)
    s.save()


def s_checklist(pdf, n):
    m, zero = n["main"], n["zero"]
    s = Slide(pdf, 13)
    s.header("The brief, point by point", "What the problem asked, and what we show")
    rows = [
        ("Low-power devices contribute", "Met",
         f"4 devices that cannot train score every update; their scores beat superquantile without them on "
         f"{m['wins']['superquantile']} of 10 seeds", "10, demo 2"),
        ("Stable when devices drop out", "Met",
         "Missing device gets weight 0, the rest carry on, it rejoins; no stalled round in 20 runs", "4, demo 5"),
        ("Data-rich device can't quietly dominate", "Partly",
         f"Its weight is measured and logged every round (0 in {zero['zero']} of {zero['rounds']}), but it still "
         "averages about as much as under FedAvg", "11"),
        ("MV: nodes with different data and compute", "Met",
         "8 nodes: uneven split with one at 60%, 20 vs 10 local steps, 4 judge-only in 4-bit", "2, 5"),
        ("MV: converges despite heterogeneity", "Met",
         f"Worst-off loss falls every seed; {n['improved']['n']} of {n['improved']['of']} device-runs end lower "
         "after 30 rounds", "8"),
        ("Stretch: dropout mid-training", "Met", "Scripted outage, rounds 6-9 of the demo run (one run, no sweep)",
         "demo 5"),
        ("Stretch: smarter aggregation vs averaging", "Met",
         "9 methods x 10 seeds against FedAvg and uniform; FedAvg keeps the lowest mean worst loss", "9, 10"),
    ]
    heads = ((0.8, "THE BRIEF ASKS"), (4.6, "STATUS"), (5.65, "WHAT WE SHOW"), (11.65, "SLIDE"))
    for x, head in heads:
        s.text(x, 1.65, head, size=9.5, color=SLATE, family=MONO)
    y = 2.05
    for ask, status, show, where in rows:
        s.rect(0.65, y - 0.1, 12.05, 0.01, BORDER, zorder=0)
        s.rich(0.8, y, [(ask, True)], 3.6, size=12.5, leading=1.25)
        s.text(4.6, y, status, size=12.5, weight="bold", color=GOLD if status == "Met" else RED)
        end = s.rich(5.65, y, [(show, False)], 5.8, size=12, color=SLATE, leading=1.25)
        s.text(11.65, y, where, size=11, color=SLATE, family=MONO)
        y = max(end, y + 2 * 12.5 / 72 * 1.25) + 0.12
    s.save()


def s_limits(pdf):
    s = Slide(pdf, 14)
    s.header("What we do not claim", "Honest limits")
    s.bullets(0.8, 1.85, [
        "Our Round 1 claim (9 of 10 seeds) was not met; FedAvg had a slightly lower worst-device loss.",
        "The 60% device still gets about as much weight as under FedAvg; we make it earned and visible, "
        "not smaller.",
        "Inference-only devices vote but cannot add new learning directions.",
        [("Robust to ", False), ("noisy", True), (" judges, not to ", False), ("dishonest", True), (" ones.", False)],
        "Judges see the proposed updates, so this does not work with secure aggregation.",
        "Simulated on one GPU with a small model (OPT-125M) and one dataset (AG News, which stands in for "
        "customer messages in the demo story).",
        "Not built yet: the HO-FL baseline, a server-held validation set, a dropout sweep, FedMGDA with "
        "true gradients.",
    ], width=11.8, size=16, gap=0.2)
    s.save()


def s_impact(pdf):
    s = Slide(pdf, 15, "dark")
    s.header("Why it matters", "Impact")
    s.bullets(0.8, 1.85, [
        [("Fairness you can measure:", True), (" we optimise for the worst-off device, not the average.", False)],
        [("Every device counts:", True), (" a device that cannot train still shapes the model, for a few "
                                         "forward passes per round.", False)],
        [("Cheap and private:", True), (" small adapters and a few numbers on the wire; data never leaves a "
                                       "device.", False)],
        [("Fits real fleets:", True), (" bank branches, clinics, retail stores, where only a few sites have "
                                      "a GPU.", False)],
        [("Next step:", True), (" run it on real customer-query data, such as BANKING77.", False)],
    ], width=11.8, size=17, gap=0.22, color="#CBD5E1", bold_color=s.t["fg"])
    s.rect(0.8, 5.45, 0.07, 0.95, AMBER_LT)
    s.rich(1.15, 5.5, [("\"Federated learning listens to the devices with the most data. "
                        "We let every device vote on what the model learns.\"", True)], 11.2, size=17,
           family=SERIF, bold_weight="semibold", leading=1.3)
    s.save()


# ---------------------------------------------------------------- presenter notes (separate PDF)

def notes_page(pdf, title, sections, columns=2):
    """A text page: [(heading, body), ...] flowed down ``columns`` columns."""
    s = Slide(pdf, None)
    s.rect(0.6, 0.3, 0.32, 0.045, GOLD)
    s.text(0.6, 0.42, title, size=20, weight="semibold", family=SERIF)
    col_w = (W - 1.2 - 0.4 * (columns - 1)) / columns
    bottom = H - 0.3
    x, y, col = 0.6, 1.0, 0
    for head, body in sections:
        n_before = len(s.fig.texts)  # if the section does not fit, remove it and redo it in the next column
        end = s.rich(x, y + 0.24, [(body, False)], col_w, size=9.5, leading=1.32)
        if end > bottom and col < columns - 1:
            for t in s.fig.texts[n_before:]:
                t.remove()
            col += 1
            x, y = 0.6 + col * (col_w + 0.4), 1.0
            end = s.rich(x, y + 0.24, [(body, False)], col_w, size=9.5, leading=1.32)
        if end > bottom:
            sys.exit(f"notes page {title!r} overflows at {head!r}; split it")
        s.text(x, y, head, size=11.5, color=GOLD, weight="bold")
        y = end + 0.14
    s.save()


def notes(pdf, n):
    m, share, zero, curves = n["main"], n["share"], n["zero"], n["curves"]
    acc_b = 100 * mean(m["accuracy"]["superquantile_referee"])
    acc_f = 100 * mean(m["accuracy"]["fedavg"])
    ci_sq = m["bootstrap_ci_95"]["superquantile"]
    big = 100 * share["superquantile_referee"]
    b = curves["superquantile_referee"]
    script = [
        ("Slide 1 - Title (15 s)", "Team name, one line: \"We built a way for devices too weak to train an AI model "
         "to still decide what it learns.\""),
        ("Slide 2 - Problem (40 s)", "One shared model, many devices, different data. Two failures: weak devices are "
         "left out; the data-rich device dominates. Land the line: average accuracy hides who loses. Then the setup: "
         "8 devices, 4 cannot train, one holds 60%."),
        ("Slide 3 - Insight (25 s)", "Training is expensive, judging is cheap: scoring an update is a few forward "
         "passes with a 4-bit copy of the model."),
        ("Slide 4 - How it works (60 s)", "Follow the numbers on the arrows: 1 the server sends the small adapter, 2 "
         "trainers send updates, 3 everyone gets all updates, 4 everyone sends back one score per update; the server "
         "mixes for the worst-off quarter. Read the grey strip aloud: Flower app for separate machines, runs simulated "
         "on one GPU."),
        ("Slide 5 - Built (30 s)", "Only LoRA B trains, so mixing is exact. Referees never backpropagate. Stress the "
         "heterogeneity: uneven data, 20 vs 10 steps, 4 judge-only devices. 9 methods, same harness."),
        ("Slide 6 - Novelty (40 s)", "Read our row last. Each known method has some columns; none has all four. "
         "FedFomo also measures benefit on clients' data, but gives each client its own model and only uses clients "
         "that train."),
        ("Slide 7 - Honest science (40 s)", "Say it confidently: our first design failed our own test 0 of 5; we "
         "switched to the fallback written in our Round 1 abstract, chosen by a rule fixed before the runs."),
        ("Slide 8 - Converges (30 s)", f"This is the minimum viable requirement. Worst-off loss {b['worst'][0]:.2f} to "
         f"{b['worst'][-1]:.2f}, accuracy {100 * b['acc'][0]:.0f}% to {100 * b['acc'][-1]:.0f}%, no stalled round. "
         f"If asked: {n['improved']['of'] - n['improved']['n']} of {n['improved']['of']} device-runs ended with a "
         "slightly higher loss than they started (both in seed 0)."),
        ("Slide 9 - Main result (45 s)", f"Accuracy: ours {acc_b:.1f}%, FedAvg {acc_f:.1f}%, within half a point. Then "
         f"say plainly: the 9-of-10 claim was not met ({m['wins']['uniform']} of 10 against uniform), and FedAvg had "
         "the lowest mean worst-device loss. Do not hurry past it."),
        ("Slide 10 - What holds (40 s)", f"The key line: adding the weak devices' scores to superquantile lowers "
         f"worst-device loss on {m['wins']['superquantile']} of 10 seeds, 95% interval {ci_sq[0]:+.4f} to "
         f"{ci_sq[1]:+.3f}, just above zero. Say that the interval is not corrected for multiple comparisons before "
         "anyone asks."),
        ("Slide 11 - Audit (30 s)", f"The 60% device gets {big:.0f}% of the weight, like FedAvg. The point is not that "
         f"it is held back: it earns weight only when the others measure that it helps them; it got 0 in "
         f"{zero['zero']} of {zero['rounds']} rounds."),
        ("Slide 12 - Demo (2-3 min)", "Switch to the dashboard (Guided demo, Bank story). Score table, 0% updates, red "
         "card, outage rounds. Say once that public news data stands in for customer messages."),
        ("Slide 13 - Brief (30 s)", "Walk down the status column. Say the one \"Partly\" yourself before a judge does."),
        ("Slide 14 - Limits (20 s)", "Read them calmly. Saying limits first removes the judges' easiest questions."),
        ("Slide 15 - Impact (30 s)", "Benefits, the bank example, the next step, then the closing line. Stop and wait "
         "for questions."),
    ]
    notes_page(pdf, "Speaker script (about 8 minutes plus the demo)", script)
    qa = [
        ("FedAvg had a lower worst-device loss. Why use yours?", "FedAvg cannot include devices that do not train. "
         "Ours matches its accuracy within half a point while weak devices take part in every decision, and every "
         "decision is audited. What we show is that their votes add value, not that we beat FedAvg."),
        (f"The 60% device still gets {big:.0f}% of the weight.", f"It earns it: the other devices measured that its "
         f"update helps them; when it does not, its weight drops (0 in {zero['zero']} of {zero['rounds']} rounds). "
         "The brief asks that it not dominate quietly, and ours cannot: the share and the reason are logged."),
        ("How do the devices communicate?", "Star topology through the server, never device to device. Down: the LoRA "
         "adapter and the round's updates. Up: a trainer's update, and from every device one score per update with "
         "an error bar. Flower messages: hello, train, evaluate, realised."),
        ("Did you run it on separate machines?", "The Flower app is built for that (one server, one client process per "
         "device). The runs we show are simulated on one GPU with the same round code; a test checks the two give "
         "identical results."),
        ("How is this different from FedFomo?", "FedFomo also scores other models on local data, but only clients "
         "that train take part and each client gets its own personalised model. We keep one shared model, let "
         "devices that cannot train vote, and optimise for the worst-off quarter."),
        ("Why did you change method?", "Our first referee program could refuse updates. It refused almost all of them "
         "and lost the pilot 0 of 5. The switch to superquantile was declared in our Round 1 abstract before any run."),
        ("Is the interval above zero just luck?", f"It might be: {ci_sq[0]:+.4f} is barely above zero and not "
         "corrected for multiple comparisons. We report it as our strongest signal, not as proof."),
        ("What is superquantile aggregation?", "Instead of the average loss, it optimises the average of the worst "
         "quarter of losses. Our version uses every device's scores, including the weak judges."),
        ("What if a judge lies?", "We do not defend against dishonest judges, only noisy ones. It is on our limits "
         "slide."),
        ("What if devices drop out?", "A missing device gets weight 0 and its scores are filled with the worst score "
         "any present device gave, so absence never makes an update look better. A Flower node that restarts rejoins "
         "before the next round."),
        ("Is the bank data real?", "No. The demo story uses AG News, a public 4-category text dataset, as a stand-in "
         "for customer messages. Real customer-query data (for example BANKING77) is our next step."),
        ("Does it scale to bigger models?", "Not tested beyond OPT-125M. The judges' cost grows with the number of "
         "proposals per round, not with training cost."),
        ("How do we know it is not cherry-picked?", "Seeds and selection rules were written before the runs; "
         "development, pilot and main seeds are separate; every run records its commit and environment, and the "
         "tables rebuild exactly from the raw runs."),
    ]
    notes_page(pdf, "Likely judge questions", qa)
    prep = [
        ("Before the finals", "Decide who presents which part (about 8 minutes plus demo; confirm the official time "
         "limit). Rehearse the demo three times on the presentation laptop with the network off. Practise each answer "
         "on the previous page in under 30 seconds."),
        ("Demo laptop", "Project pitch_deck.pdf only; keep this notes file on a phone or printed. Start the dashboard "
         "with docs/FINALS_DEMO.md; the three demo runs must be in runs/."),
        ("Numbers to know by heart", f"Accuracy ours {acc_b:.1f}% vs FedAvg {acc_f:.1f}%. Against textbook "
         f"superquantile: {m['wins']['superquantile']} of 10. Against uniform: {m['wins']['uniform']} of 10. Against "
         f"FedAvg: {m['wins']['fedavg']} of 10. Weight on the 60% device: {big:.0f}%, zero in {zero['zero']} of "
         f"{zero['rounds']} rounds."),
        ("Source of every number", "docs/midway/main_summary.json and extra_summary.json (rebuilt from the run folders "
         "with --summarize-only); the device share, zero-weight rounds and curves from runs/main, cached in "
         "docs/pitch/deck_numbers.json. Rebuild with python docs/pitch/build_pitch_deck.py."),
    ]
    notes_page(pdf, "Pitcher's prep", prep)


def main() -> tuple[Path, Path]:
    n = load_numbers()
    with PdfPages(OUT) as pdf:
        for build in (s_title, s_problem, s_insight, s_architecture, s_built, s_novelty, s_rigour):
            build(pdf)
        for build in (s_converge, s_main_result, s_paired, s_audit):
            build(pdf, n)
        s_demo(pdf)
        s_checklist(pdf, n)
        s_limits(pdf)
        s_impact(pdf)
        info = pdf.infodict()
        info["Title"] = "Referee Devices - finals pitch"
        info["Author"] = "Team Ember Syndicate"
    with PdfPages(OUT_NOTES) as pdf:
        notes(pdf, n)
        info = pdf.infodict()
        info["Title"] = "Referee Devices - presenter notes"
        info["Author"] = "Team Ember Syndicate"
    print(OUT)
    print(OUT_NOTES)
    return OUT, OUT_NOTES


if __name__ == "__main__":
    main()
