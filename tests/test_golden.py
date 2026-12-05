"""The six existing arms still compute exactly what they computed at commit 8fb6017.

On the machine that recorded the fixture (same torch and platform) the trace is compared with
the fixture. Elsewhere a different CPU changes the last digits, so the trace is compared with
one recorded at 8fb6017 on this machine (temporary git worktree, ``tests/golden/record.py``).
Both comparisons are exact.
"""
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.golden.trace import GOLDEN_ARMS, trace

FIXTURE = Path(__file__).parent / "golden" / "arms_8fb6017.json"
ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = "8fb60172de26f6961cc1d30bd8ab4cc237426fea"


def _same_env(gold: dict) -> bool:
    return gold["torch"] == torch.__version__ and gold["platform"] == platform.platform()


@pytest.fixture(scope="session")
def published_trace_here(tmp_path_factory) -> dict:
    """The six arms' trace at 8fb6017, recorded on this machine."""
    tmp = tmp_path_factory.mktemp("golden_8fb6017")
    tree, out = tmp / "published", tmp / "published.json"
    r = subprocess.run(["git", "worktree", "add", "--detach", str(tree), PUBLISHED], cwd=ROOT,
                       capture_output=True, text=True)
    if r.returncode:
        pytest.fail(f"cannot check out {PUBLISHED[:7]} in a worktree (a full clone is needed): {r.stderr}")
    try:
        shutil.copytree(ROOT / "tests" / "golden", tree / "tests" / "golden", dirs_exist_ok=True)
        r = subprocess.run([sys.executable, "tests/golden/record.py", "--out", str(out)], cwd=tree,
                           capture_output=True, text=True)
        if r.returncode or not out.exists():
            pytest.fail(f"recording the trace at {PUBLISHED[:7]} failed: {r.stderr[-2000:]}")
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(tree)], cwd=ROOT, capture_output=True)
    return json.loads(out.read_text())


@pytest.mark.parametrize("arm", GOLDEN_ARMS)
def test_existing_arm_matches_8fb6017(tmp_path, tiny_factory, arm, request):
    gold = json.loads(FIXTURE.read_text())
    got = trace(arm, tmp_path, tiny_factory)
    ref = gold if _same_env(gold) else request.getfixturevalue("published_trace_here")
    for key in ("b", "w", "test_loss"):
        assert got[key] == ref["arms"][arm][key]


def test_fixture_was_recorded_at_the_published_commit():
    assert json.loads(FIXTURE.read_text())["commit"].startswith("8fb6017")


def test_recording_made_here_is_at_the_published_commit(published_trace_here):
    assert published_trace_here["commit"].startswith("8fb6017")


def test_recording_made_here_matches_the_fixture_on_the_fixture_machine(published_trace_here):
    gold = json.loads(FIXTURE.read_text())
    if not _same_env(gold):
        pytest.skip("fixture recorded on another torch/platform; nothing to compare the recording with")
    assert published_trace_here["arms"] == gold["arms"]
