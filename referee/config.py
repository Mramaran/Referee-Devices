from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

ARMS = ("fedavg", "uniform", "referee", "referee_trainers_only", "superquantile",
        "superquantile_referee", "vote_referee", "fedmgda", "fedprox")
# arms whose weights come from the referee linear program (``mix.solve_mix``)
LP_ARMS = ("referee", "referee_trainers_only", "superquantile_referee")
QUANTS = ("fp32", "8bit", "4bit")


def rows_for_arm(arm: str, n_trainers: int) -> slice:
    """Rows of the N-device score table that an arm's mix reads: the trainers only for
    ``referee_trainers_only``, every device otherwise."""
    return slice(0, n_trainers) if arm == "referee_trainers_only" else slice(None)


def parse_drop(s: str, n_devices: int, n_trainers: int, rounds: int) -> dict[int, frozenset[int]]:
    """Scripted outage: ``"DEVICE:FIRST-LAST,DEVICE:ROUND,..."`` -> {round: 0-based absent devices}.

    Devices are numbered 1..n_devices as on the dashboard; rounds are inclusive and must lie in
    2..rounds. Overlapping entries merge. Only rounds with someone absent appear in the result.
    """
    absent: dict[int, set[int]] = {}
    for raw in s.split(","):
        entry = raw.strip()
        if not entry:
            continue
        dev, sep, span = entry.partition(":")
        first, dash, last = span.partition("-")
        try:
            dev_n, lo = int(dev), int(first)
            hi = int(last) if dash else lo
        except ValueError:
            raise ValueError(f"drop entry {entry!r}: expected DEVICE:FIRST-LAST or DEVICE:ROUND") from None
        if not sep:
            raise ValueError(f"drop entry {entry!r}: expected DEVICE:FIRST-LAST or DEVICE:ROUND")
        if not 1 <= dev_n <= n_devices:
            raise ValueError(f"drop entry {entry!r}: device must be 1..{n_devices}")
        if not 2 <= lo <= hi <= rounds:
            raise ValueError(f"drop entry {entry!r}: rounds must satisfy 2 <= FIRST <= LAST <= {rounds}")
        for r in range(lo, hi + 1):
            absent.setdefault(r, set()).add(dev_n - 1)
    for r, devs in sorted(absent.items()):
        if all(i in devs for i in range(n_trainers)):
            raise ValueError(f"drop {s!r}: round {r} has no trainer present")
    return {r: frozenset(devs) for r, devs in sorted(absent.items())}


def full_step(arm: str) -> bool:
    """True for arms whose linear program forces ``sum(w) = 1`` (never a zero update)."""
    return arm == "superquantile_referee"


@dataclass
class RunConfig:
    name: str
    seed: int
    arm: str = "referee"
    n_trainers: int = 2
    n_infer_only: int = 3
    rounds: int = 30
    local_steps: list[int] | None = None  # None -> 20 for device 0, 10 for others
    lr: float = 1e-4
    train_batch: int = 16
    score_batch: int = 64
    max_len: int = 128
    dirichlet_alpha: float = 0.5
    big_share: float = 0.6
    lam: float = 1.0
    tail_frac: float = 0.25
    se_cut: float = 1.0
    infer_quant: str = "4bit"
    max_train: int = 20000
    max_test: int = 4000
    out_dir: str = "runs"
    mu: float = 0.0  # FedProx proximal weight; only for arm "fedprox"
    drop: str = ""  # scripted outage, see parse_drop; "" = every device present every round

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"unknown arm {self.arm!r}; expected one of {ARMS}")
        if self.infer_quant not in QUANTS:
            raise ValueError(f"unknown infer_quant {self.infer_quant!r}; expected one of {QUANTS}")
        if self.n_trainers < 1:
            raise ValueError(f"n_trainers must be >= 1, got {self.n_trainers}")
        if self.n_infer_only < 0:
            raise ValueError(f"n_infer_only must be >= 0, got {self.n_infer_only}")
        if self.arm == "fedprox":
            if not (math.isfinite(self.mu) and self.mu > 0):
                raise ValueError(f"mu must be finite and > 0 for arm 'fedprox', got {self.mu!r}")
        elif self.mu != 0:
            raise ValueError(f"mu must be 0 unless arm is 'fedprox', got mu={self.mu!r} with arm {self.arm!r}")
        if self.local_steps is not None:
            self.local_steps = [int(x) for x in self.local_steps]
            if len(self.local_steps) != self.n_trainers:
                raise ValueError(f"local_steps has {len(self.local_steps)} entries, expected one "
                                 f"per trainer ({self.n_trainers})")
        parse_drop(self.drop, self.n_devices, self.n_trainers, self.rounds)

    def absent(self, r: int) -> frozenset[int]:
        """0-based devices offline in round ``r`` under ``drop`` (empty when none)."""
        return parse_drop(self.drop, self.n_devices, self.n_trainers, self.rounds).get(r, frozenset())

    @property
    def n_devices(self) -> int:
        return self.n_trainers + self.n_infer_only

    def as_dict(self) -> dict:
        """All fields; ``mu`` (when 0) and ``drop`` (when "") are left out so older configs stay
        byte-identical."""
        d = asdict(self)
        if d["mu"] == 0:
            del d["mu"]
        if d["drop"] == "":
            del d["drop"]
        return d

    def to_json(self, path) -> None:
        Path(path).write_text(json.dumps(self.as_dict(), indent=2))

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        """Build from plain data (JSON); unknown keys raise."""
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown RunConfig keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_json(cls, path) -> "RunConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))
