from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class RunConfig:
    name: str
    seed: int
    arm: str = "referee"
    n_trainers: int = 2
    n_infer_only: int = 3
    rounds: int = 30
    local_steps: list[int] | None = None  # None -> 20 for device 0, 10 for others
    lr: float = 5e-4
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

    @property
    def n_devices(self) -> int:
        return self.n_trainers + self.n_infer_only

    def to_json(self, path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path) -> "RunConfig":
        d = json.loads(Path(path).read_text())
        if d.get("local_steps") is not None:
            d["local_steps"] = list(d["local_steps"])
        return cls(**d)
