"""Run one federated experiment: ``python scripts/run.py --config cfg.json`` or flags.

Every RunConfig field has a flag (``--local-steps 20,10``). Seeds 0-9 (main experiment)
and 100-104 (pilot) are refused unless ``--allow-reserved-seed`` is passed; those seeds
are run only by their own scripts.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from referee.config import RunConfig  # noqa: E402

RESERVED_SEEDS = set(range(0, 10)) | set(range(100, 105))


def _int_list(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", help="RunConfig JSON; when given, the field flags are ignored")
    p.add_argument("--allow-reserved-seed", action="store_true",
                   help="permit seeds 0-9 and 100-104")
    for f in dataclasses.fields(RunConfig):
        flag = "--" + f.name.replace("_", "-")
        required = f.default is dataclasses.MISSING
        if f.name == "local_steps":
            p.add_argument(flag, type=_int_list, default=None, help="comma-separated, one per trainer")
            continue
        typ = {"int": int, "float": float, "str": str}[f.type if isinstance(f.type, str) else f.type.__name__]
        p.add_argument(flag, type=typ, default=None if required else f.default,
                       help="required unless --config" if required else f"default {f.default}")
    return p


def parse_config(argv=None, parser=None) -> RunConfig:
    parser = parser or _parser()
    args = parser.parse_args(argv)
    if args.config:
        return RunConfig.from_json(args.config)
    values = {f.name: getattr(args, f.name) for f in dataclasses.fields(RunConfig)}
    missing = [k for k in ("name", "seed") if values[k] is None]
    if missing:
        parser.error("missing " + ", ".join("--" + m for m in missing) + " (or pass --config)")
    return RunConfig(**values)


def main(argv=None) -> Path:
    parser = _parser()
    cfg = parse_config(argv, parser)
    allow = parser.parse_args(argv).allow_reserved_seed
    if cfg.seed in RESERVED_SEEDS and not allow:
        parser.error(f"seed {cfg.seed} is reserved (0-9 main, 100-104 pilot); "
                     "pass --allow-reserved-seed to run it anyway")
    from referee.engine import run

    d = run(cfg)
    print(d)
    return d


if __name__ == "__main__":
    main()
