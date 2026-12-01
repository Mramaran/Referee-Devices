from __future__ import annotations

import dataclasses
import json
from dataclasses import asdict, dataclass
from pathlib import Path

ARMS = ("fedavg", "uniform", "referee", "referee_trainers_only")
QUANTS = ("fp32", "8bit", "4bit")


def rows_for_arm(arm: str, n_trainers: int) -> slice:
    """Rows of the N-device score table that an arm's mix reads: the trainers only for
    ``referee_trainers_only``, every device otherwise."""
    return slice(0, n_trainers) if arm == "referee_trainers_only" else slice(None)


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
    # Step ladder: sizes at which the referee arms score every proposal, comma-separated
    # ("1,0.5,0.25"). "1" = full size only (the original behaviour).
    step_scales: str = "1"
    max_train: int = 20000
    max_test: int = 4000
    out_dir: str = "runs"

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"unknown arm {self.arm!r}; expected one of {ARMS}")
        if self.infer_quant not in QUANTS:
            raise ValueError(f"unknown infer_quant {self.infer_quant!r}; expected one of {QUANTS}")
        self.step_scales = str(self.step_scales)
        try:
            sc = self.scales
        except ValueError:
            raise ValueError(f"step_scales must be comma-separated numbers, got {self.step_scales!r}")
        if not sc or len(set(sc)) != len(sc) or any(not 0 < s <= 1 for s in sc):
            raise ValueError(f"step_scales must be distinct values in (0, 1], got {self.step_scales!r}")
        if self.n_trainers < 1:
            raise ValueError(f"n_trainers must be >= 1, got {self.n_trainers}")
        if self.n_infer_only < 0:
            raise ValueError(f"n_infer_only must be >= 0, got {self.n_infer_only}")
        if self.local_steps is not None:
            self.local_steps = [int(x) for x in self.local_steps]
            if len(self.local_steps) != self.n_trainers:
                raise ValueError(f"local_steps has {len(self.local_steps)} entries, expected one "
                                 f"per trainer ({self.n_trainers})")

    @property
    def scales(self) -> tuple[float, ...]:
        return tuple(float(x) for x in self.step_scales.split(",") if x.strip())

    @property
    def n_devices(self) -> int:
        return self.n_trainers + self.n_infer_only

    def to_json(self, path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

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
