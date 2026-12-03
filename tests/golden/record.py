"""Record the golden fixture: ``python tests/golden/record.py --out <path>``.

Run it with the checkout to record from as the working directory; that checkout's
``referee`` package and ``tests/conftest.py`` are imported (cwd is put first on sys.path).
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import torch  # noqa: E402

import conftest  # noqa: E402
import referee  # noqa: E402
from tests.golden.trace import GOLDEN_ARMS, trace  # noqa: E402


def _base_factory():
    fixture = conftest.tiny_base_factory
    inner = getattr(fixture, "__wrapped__", None) or fixture.__pytest_wrapped__.obj
    return inner()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    ref_file = Path(referee.__file__).resolve()
    if ROOT.resolve() not in ref_file.parents:
        raise SystemExit(f"referee imported from {ref_file}, not from {ROOT}")
    print("referee imported from:", ref_file, flush=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    factory = conftest.TinyFactory(_base_factory())
    arms = {}
    with tempfile.TemporaryDirectory() as tmp:
        for arm in GOLDEN_ARMS:
            print("recording", arm, flush=True)
            arms[arm] = trace(arm, Path(tmp) / arm, factory)
    out.write_text(json.dumps({"commit": commit, "torch": torch.__version__,
                               "platform": platform.platform(), "arms": arms}))


if __name__ == "__main__":
    main()
