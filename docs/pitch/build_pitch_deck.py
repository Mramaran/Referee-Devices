"""Build the finals pitch deck: ``python docs/pitch/build_pitch_deck.py`` -> docs/pitch/pitch_deck.pdf.

Every result number comes from the committed summaries (docs/midway/main_summary.json and
extra_summary.json). The big-data device's weight share is computed from runs/main/ when those
run folders are present and cached in docs/pitch/deck_numbers.json, so the deck also builds on
a machine without them.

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
from matplotlib.patches import Ellipse, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MIDWAY = ROOT / "docs" / "midway"
OUT = HERE / "pitch_deck.pdf"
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
RED, RED_BG = "#B42318", "#FDF1F0"

THEMES = {
    "light": {"bg": PAPER, "fg": INK, "muted": SLATE, "accent": GOLD, "mark": AMBER, "rule": BORDER},
    "dark": {"bg": INK, "fg": "#F1F5F9", "muted": "#94A3B8", "accent": AMBER_LT, "mark": AMBER_LT,
             "rule": "#334155"},
    "amber": {"bg": AMBER, "fg": INK, "muted": "#451A03", "accent": INK, "mark": INK, "rule": "#B45309"},
}

W, H = 13.333, 7.5  # inches, 16:9
N_SLIDES = 14
FOOTER = "REFEREE DEVICES  ·  EMBER SYNDICATE  ·  PERCEPTRON 2026"
QUICKSTART_URL = "https://github.com/Mramaran/perceptron-fl/blob/main/docs/QUICKSTART.md"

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
    return {"main": main, "extra": extra, "share": big_device_share()}


def big_device_share() -> dict:
    """Mean weight on device 0's (60% of the data) update, over all rounds then the 10 seeds."""
    runs = ROOT / "runs" / "main"
    arms = list(ARM_LABEL)
    if all(len(list(runs.glob(f"{a}_s*"))) == 10 for a in arms):
        share = {}
        for a in arms:
            per_seed = []
            for d in sorted(runs.glob(f"{a}_s*")):
                rec: dict[int, dict] = {}
                for line in (d / "audit.jsonl").read_text().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        rec.setdefault(r["round"], {}).update(r)
                w = [r["own_weight"][0] for r in rec.values()
                     if r.get("own_weight") and r["own_weight"][0] is not None]
                if not w:
                    sys.exit(f"{d}: no own_weight in audit.jsonl")
                per_seed.append(sum(w) / len(w))
            share[a] = sum(per_seed) / len(per_seed)
        CACHE.write_text(json.dumps(
            {"big_device_share": share,
             "source": "runs/main/<arm>_s<seed>/audit.jsonl own_weight[0]; mean over rounds, then over seeds 0-9"},
            indent=2) + "\n")
        return share
    if CACHE.exists():
        return json.loads(CACHE.read_text())["big_device_share"]
    sys.exit("need runs/main/ (5 methods x 10 seeds) or docs/pitch/deck_numbers.json")


def mean(xs) -> float:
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

    def rect(self, x, y, w, h, color, edge=None, zorder=1):
        self.fig.patches.append(Rectangle((self.fx(x), self.fy(y + h)), w / W, h / H,
                                          transform=self.fig.transFigure, facecolor=color,
                                          edgecolor=edge or "none", linewidth=1, zorder=zorder))

    def dot(self, cx, cy, d, face, edge=None, lw=1.6, zorder=3):
        self.fig.patches.append(Ellipse((self.fx(cx), self.fy(cy)), d / W, d / H, transform=self.fig.transFigure,
                                        facecolor=face, edgecolor=edge or face, linewidth=lw, zorder=zorder))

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
    s.bullets(0.8, 2.0, [
        "We want to fine-tune one shared AI model on many scattered devices: phones, old laptops, "
        "branch PCs, edge boxes. Each has its own data.",
        [("Most of them are too weak to train.", True),
         (" Normal federated learning only listens to devices that can train.", False)],
        [("The data-rich device wins.", True),
         (" FedAvg averages by data size, so the model fits the biggest device.", False)],
        [("Average accuracy looks fine and hides", False), (" who the model is failing", True), (".", False)],
    ], width=11.5, size=20, gap=0.34, color="#CBD5E1", bold_color=s.t["fg"])
    s.save()


def s_concrete(pdf):
    s = Slide(pdf, 3, "dark")
    s.header("The problem, concretely", "What that looks like")
    rows = [("Device 1 (60% of data)", 1.0, AMBER_LT), ("Device 2", 0.25, "#475569"), ("Device 3", 0.17, "#475569"),
            ("Device 4", 0.13, "#475569"), ("Devices 5-8 (cannot train)", 0.11, "#334155")]
    for i, (name, frac, col) in enumerate(rows):
        y = 1.95 + i * 0.72
        s.text(0.8, y + 0.08, name, size=14, color=s.t["fg"] if i == 0 else "#CBD5E1",
               weight="bold" if i == 0 else "normal")
        s.rect(4.2, y, 7.6 * frac, 0.42, col)
    s.text(4.2 + 7.6 + 0.15, 1.95 + 0.07, "60%", size=15, color=AMBER_LT, weight="bold", family=MONO)
    s.text(4.2, 5.6, "Share of training data in our test setup (illustrative bar lengths; the 60% device is real)",
           size=10, color=s.t["muted"], style="italic")
    s.text(0.8, 6.2, "The model learns what Device 1 needs. Devices 5-8 never get a say.",
           size=19, color=AMBER_LT, weight="bold")
    s.save()


def s_insight(pdf):
    s = Slide(pdf, 4, "amber")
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


def s_how(pdf):
    s = Slide(pdf, 5)
    s.header("Our solution", "How it works: four steps every round")
    steps = [("Propose", "Capable devices fine-tune a small LoRA adapter and send the update."),
             ("Judge", "Every device, weak ones too, scores each update on its own data."),
             ("Combine", "The server mixes the updates to protect the worst-off quarter of devices."),
             ("Audit", "Every round logs each device's share and predicted vs. real gain.")]
    for i, (head, body) in enumerate(steps):
        x = 0.8 + i * 3.0
        key = i == 2
        if key:
            s.rect(x - 0.2, 1.8, 2.9, 3.4, PANEL, zorder=0)
        s.rect(x, 2.0, 2.5, 0.045, AMBER if key else INK)
        s.text(x, 2.25, f"0{i + 1}", size=30, color=GOLD, family=MONO)
        s.text(x, 3.0, head, size=18, weight="bold")
        s.rich(x, 3.5, [(body, False)], 2.45, size=14, color=SLATE)
    s.rich(0.8, 5.6, [("Combine step: superquantile aggregation over all devices' scores "
                       "(weights sum to 1, so the model moves every round).", False)], 11.7, size=13, color=SLATE)
    s.save()


def s_cheap(pdf):
    s = Slide(pdf, 6)
    s.header("Our solution", "Why it is cheap")
    cells = [("Small updates", "Only the LoRA B matrix is trained; A is frozen and shared, so averaging B averages "
                               "the weight change exactly."),
             ("Weak devices never train", "They run a 4-bit model and do forward passes only."),
             ("Light network traffic", "The adapter goes out, a few loss numbers come back. Raw data and the full "
                                       "model never leave a device."),
             ("Dropout-tolerant", "A missing judge is filled with the worst score any present device gave, so an "
                                  "absence never makes an update look better.")]
    for k, (head, body) in enumerate(cells):
        x, y = 0.8 + (k % 2) * 6.0, 1.85 + (k // 2) * 2.2
        s.rect(x, y, 5.7, 1.95, "#FFFFFF", edge=BORDER)
        s.rect(x, y, 0.07, 1.95, AMBER, zorder=2)
        s.text(x + 0.38, y + 0.3, head, size=18, weight="bold")
        s.rich(x + 0.38, y + 0.8, [(body, False)], 5.0, size=14.5, color=SLATE)
    s.save()


def s_built(pdf):
    s = Slide(pdf, 7)
    s.header("Working system", "What we built")
    s.bullets(0.8, 1.85, [
        [("OPT-125M + LoRA (PEFT), federated with ", False), ("Flower", True),
         ("; our own engine gives identical results to the Flower app.", False)],
        "AG News, uneven (Dirichlet) label split; one device holds 60% of the data.",
        "8 devices: 4 can train, 4 inference-only (4-bit). 30 rounds per run.",
        [("9 methods in the same harness: ", True),
         ("FedAvg, FedProx, uniform mixing, FedMGDA (simple version), textbook superquantile, "
          "ours without the weak devices, accept/reject-only judges, a smaller scoring batch, and ours.", False)],
        "Full audit log per round; every run records its commit, machine and package versions; "
        "the result tables rebuild exactly from the run folders.",
        [("Live dashboard", True), (" that follows a run round by round, with a bank-branch story mode.", False)],
    ], width=11.8, size=16, gap=0.22)
    s.save()


def s_rigour(pdf):
    s = Slide(pdf, 8)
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
    share = n["share"]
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
         (", the worst-off first. When it hurts them, its weight drops to 0.", False)],
        [("Every round's weights and votes are in the audit log and on the dashboard: it cannot "
          "dominate ", False), ("quietly", True), (".", False)],
    ], width=4.5, size=14, gap=0.24)
    s.save()


def s_demo(pdf):
    s = Slide(pdf, 12)
    s.header("Finals", "Live demo: one bank, eight branches")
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


def s_limits(pdf):
    s = Slide(pdf, 13)
    s.header("What we do not claim", "Honest limits")
    s.bullets(0.8, 1.85, [
        "Our Round 1 claim (9 of 10 seeds) was not met; FedAvg had a slightly lower worst-device loss.",
        "Inference-only devices vote but cannot add new learning directions.",
        [("Robust to ", False), ("noisy", True), (" judges, not to ", False), ("dishonest", True), (" ones.", False)],
        "Judges see the proposed updates, so this does not work with secure aggregation.",
        "Simulated on one GPU with a small model (OPT-125M) and one dataset (AG News, which stands in for "
        "customer messages in the demo story).",
        "Not built yet: the HO-FL baseline, a server-held validation set, a dropout sweep, FedMGDA with "
        "true gradients.",
    ], width=11.8, size=16, gap=0.22)
    s.save()


def s_impact(pdf):
    s = Slide(pdf, 14, "dark")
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
    s.rect(0.8, 5.35, 0.07, 0.95, AMBER_LT)
    s.rich(1.15, 5.4, [("\"Federated learning listens to the devices with the most data. "
                        "We let every device vote on what the model learns.\"", True)], 11.2, size=17,
           family=SERIF, bold_weight="semibold", leading=1.3)
    label = "Run it yourself (GPU or CPU, copy-paste setup):"
    s.text(0.8, 6.62, label, size=12, color=s.t["muted"])
    link = s.text(0.8 + s.width(label + " ", 12), 6.64, QUICKSTART_URL, size=11, color=AMBER_LT, family=MONO)
    link.set_url(QUICKSTART_URL)
    s.save()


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
    m, share = n["main"], n["share"]
    acc_b = 100 * mean(m["accuracy"]["superquantile_referee"])
    acc_f = 100 * mean(m["accuracy"]["fedavg"])
    ci_sq = m["bootstrap_ci_95"]["superquantile"]
    big = 100 * share["superquantile_referee"]
    script = [
        ("Slide 1 - Title (15 s)", "Team name, one line: \"We built a way for devices too weak to train an AI model "
         "to still decide what it learns.\""),
        ("Slide 2 - Problem (40 s)", "One shared model, many devices, different data. Two failures: weak devices are "
         "left out; the data-rich device dominates. Land the last line: average accuracy hides who loses."),
        ("Slide 3 - Concrete picture (25 s)", "In our setup one device holds 60% of the data and four of eight cannot "
         "train. Bar lengths for devices 2-8 are illustrative; do not quote them."),
        ("Slide 4 - Insight (30 s)", "Training is expensive, judging is cheap: scoring an update is a few forward "
         "passes with a 4-bit copy of the model."),
        ("Slide 5 - Solution (60 s)", "Walk the four steps slowly. Combine: the mix that is best for the worst-off "
         "quarter; weights sum to 1, so the model keeps moving. Audit: who got what share and whether the predicted "
         "gain happened."),
        ("Slide 6 - Cheap (30 s)", "Only LoRA B trains. Weak devices never backpropagate. A missing judge gets the "
         "worst score any present device gave."),
        ("Slide 7 - Built (30 s)", "Real system: OPT-125M, LoRA, Flower, 8 devices, 9 methods in the same code so the "
         "comparison is fair. Mention the dashboard you will show."),
        ("Slide 8 - Honest science (45 s)", "Say it confidently: our first design failed our own test 0 of 5; we "
         "switched to the fallback written in our Round 1 abstract, chosen by a rule fixed before the runs."),
        ("Slide 9 - Main result (45 s)", f"Accuracy: ours {acc_b:.1f}%, FedAvg {acc_f:.1f}%, within half a point. Then "
         f"say plainly: the 9-of-10 claim was not met ({m['wins']['uniform']} of 10 against uniform), and FedAvg had "
         "the lowest mean worst-device loss. Do not hurry past it."),
        ("Slide 10 - What holds (45 s)", f"The key line: adding the weak devices' scores to superquantile lowers "
         f"worst-device loss on {m['wins']['superquantile']} of 10 seeds, 95% interval {ci_sq[0]:+.4f} to "
         f"{ci_sq[1]:+.3f}, just above zero. Devices that cannot train still add value. Say that the interval is not "
         "corrected for multiple comparisons before anyone asks."),
        ("Slide 11 - Audit (30 s)", f"The 60% device gets {big:.0f}% of the weight, like FedAvg. The point is not that "
         "it is held back: it earns weight only when the others measure that it helps them, and every share is "
         "visible."),
        ("Slide 12 - Demo (2-3 min)", "Dashboard with Bank story on. Narrate what to look at: the score table, the 0% "
         "updates, the red card. Say once that public news data stands in for customer messages. Backup run ready."),
        ("Slide 13 - Limits (30 s)", "Read them calmly. Saying limits first removes the judges' easiest questions."),
        ("Slide 14 - Impact (30 s)", "Three benefits, the bank-branch example, the next step (real customer queries), "
         "then the closing line. Stop and wait for questions."),
    ]
    notes_page(pdf, "Speaker script", script)
    qa = [
        ("FedAvg had a lower worst-device loss. Why use yours?", "FedAvg cannot include devices that do not train. "
         "Ours matches its accuracy within half a point while weak devices take part in every decision, and every "
         "decision is audited. What we show is that their votes add value, not that we beat FedAvg."),
        (f"The 60% device still gets {big:.0f}% of the weight.", "It earns it: the other devices, the worst-off first, "
         "measured that its update helps them; when it hurts them, its weight drops to 0. The problem statement asks "
         "that it not dominate quietly, and ours cannot: the share and the reason are logged every round."),
        ("Why did you change method?", "Our first referee program could refuse updates. It refused almost all of them "
         "and lost the pilot 0 of 5. The switch to superquantile was declared in our Round 1 abstract before any run."),
        ("Is the interval above zero just luck?", f"It might be: {ci_sq[0]:+.4f} is barely above zero and not "
         "corrected for multiple comparisons. We report it as our strongest signal, not as proof."),
        ("What is superquantile aggregation?", "Instead of the average loss, it optimises the average of the worst "
         "quarter of losses. Our version uses every device's scores, including the weak judges."),
        ("What if a judge lies?", "We do not defend against dishonest judges, only noisy ones. It is on our limits "
         "slide."),
        ("What if devices drop out?", "A missing judge gets the worst score any present device gave, so absence never "
         "makes an update look better. Flower nodes that go offline rejoin at the next round."),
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
        ("Before the finals", "Decide who presents which part (about 7 minutes plus demo; confirm the official time "
         "limit). Rehearse the demo three times on the presentation laptop with the network off. Practise each answer "
         "on the previous page in under 30 seconds."),
        ("Demo laptop", "git pull on main; set up with docs/QUICKSTART.md (GPU or CPU path); run the tests once (about "
         "2-3 minutes); start the dashboard; record one full 5-round run as the backup and keep its folder in runs/. "
         "Open the dashboard with ?story=bank. On a CPU-only laptop, replay a run recorded on a GPU machine."),
        ("Numbers to know by heart", f"Accuracy ours {acc_b:.1f}% vs FedAvg {acc_f:.1f}%. Against textbook "
         f"superquantile: {m['wins']['superquantile']} of 10. Against uniform: {m['wins']['uniform']} of 10. Against "
         f"FedAvg: {m['wins']['fedavg']} of 10. Weight on the 60% device: {big:.0f}%."),
        ("Source of every number", "docs/midway/main_summary.json and extra_summary.json (rebuilt from the run folders "
         "with --summarize-only); the device share from the runs/main audit logs, cached in "
         "docs/pitch/deck_numbers.json. Rebuild this deck with python docs/pitch/build_pitch_deck.py."),
    ]
    notes_page(pdf, "Pitcher's prep", prep)


def main() -> Path:
    n = load_numbers()
    with PdfPages(OUT) as pdf:
        for build in (s_title, s_problem, s_concrete, s_insight, s_how, s_cheap, s_built, s_rigour):
            build(pdf)
        for build in (s_main_result, s_paired, s_audit):
            build(pdf, n)
        for build in (s_demo, s_limits, s_impact):
            build(pdf)
        notes(pdf, n)
        info = pdf.infodict()
        info["Title"] = "Referee Devices - finals pitch"
        info["Author"] = "Team Ember Syndicate"
    print(OUT)
    return OUT


if __name__ == "__main__":
    main()
