"""Run one federated experiment: ``python scripts/run.py --config cfg.json`` or flags.

Every RunConfig field has a flag (``--local-steps 20,10``); combining ``--config`` with a
field flag is an error. A relative ``out_dir`` resolves against the repo root (as in
scripts/pilot.py); the resolved config is printed before the run. Seeds 0-9 (main
experiment) and 100-104 (pilot) are refused unless ``--allow-reserved-seed`` is passed;
those seeds are run only by their own scripts.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from referee import seeds  # noqa: E402
from referee.config import RunConfig  # noqa: E402

FIELD_FLAGS = {"--" + f.name.replace("_", "-") for f in dataclasses.fields(RunConfig)}


def _int_list(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def _parser() -> argparse.ArgumentParser:
    # no prefix matching: an abbreviated field flag would slip past the --config conflict check
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    p.add_argument("--config", help="RunConfig JSON; cannot be combined with field flags")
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


def _field_flags_given(argv) -> list[str]:
    argv = sys.argv[1:] if argv is None else argv
    return sorted({a.split("=", 1)[0] for a in argv if a.split("=", 1)[0] in FIELD_FLAGS})


def parse_config(argv=None, parser=None) -> RunConfig:
    parser = parser or _parser()
    args = parser.parse_args(argv)
    if args.config:
        given = _field_flags_given(argv)
        if given:
            parser.error(f"--config cannot be combined with field flags ({', '.join(given)}); "
                         "edit the JSON instead")
        try:
            return RunConfig.from_json(args.config)
        except ValueError as e:
            parser.error(f"{args.config}: {e}")
    values = {f.name: getattr(args, f.name) for f in dataclasses.fields(RunConfig)}
    missing = [k for k in ("name", "seed") if values[k] is None]
    if missing:
        parser.error("missing " + ", ".join("--" + m for m in missing) + " (or pass --config)")
    try:
        return RunConfig(**values)
    except ValueError as e:
        parser.error(str(e))


def resolve_out_dir(cfg: RunConfig) -> RunConfig:
    p = Path(cfg.out_dir)
    return dataclasses.replace(cfg, out_dir=str(p if p.is_absolute() else ROOT / p))


def main(argv=None) -> Path:
    parser = _parser()
    cfg = parse_config(argv, parser)
    allow = parser.parse_args(argv).allow_reserved_seed
    if seeds.is_reserved(cfg.seed) and not allow:
        parser.error(f"seed {cfg.seed} {seeds.RESERVED_MSG}; "
                     "pass --allow-reserved-seed to run it anyway")
    cfg = resolve_out_dir(cfg)
    print("config: " + json.dumps(dataclasses.asdict(cfg), sort_keys=True))
    from referee.engine import run

    d = run(cfg)
    print(d)
    return d


if __name__ == "__main__":
    main()
