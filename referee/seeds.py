"""Seed tiers (fixed by the plan): 0-9 main experiment, 100-104 pilot, 200-201 dev/tuning."""
from __future__ import annotations

MAIN = frozenset(range(0, 10))
PILOT = (100, 101, 102, 103, 104)
DEV = (200, 201)
RESERVED = MAIN | frozenset(PILOT)


def is_reserved(seed: int) -> bool:
    """True for seeds that only their own scripts may run (main experiment and pilot)."""
    return int(seed) in RESERVED


RESERVED_MSG = "is reserved (0-9 main, 100-104 pilot)"
