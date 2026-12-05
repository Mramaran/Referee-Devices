"""The six existing arms still compute exactly what they computed at commit 8fb6017."""
import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.golden.trace import GOLDEN_ARMS, trace

FIXTURE = Path(__file__).parent / "golden" / "arms_8fb6017.json"


@pytest.mark.parametrize("arm", GOLDEN_ARMS)
def test_existing_arm_matches_8fb6017(tmp_path, tiny_factory, arm):
    gold = json.loads(FIXTURE.read_text())
    got = trace(arm, tmp_path, tiny_factory)
    same_env = gold["torch"] == torch.__version__ and gold["platform"] == platform.platform()
    for key in ("b", "w", "test_loss"):
        if same_env:
            assert got[key] == gold["arms"][arm][key]
        else:
            np.testing.assert_allclose(got[key], gold["arms"][arm][key], rtol=0, atol=1e-6)
    if not same_env:
        warnings.warn("golden fixture recorded on another torch/platform; compared at 1e-6")


def test_fixture_was_recorded_at_the_published_commit():
    assert json.loads(FIXTURE.read_text())["commit"].startswith("8fb6017")
