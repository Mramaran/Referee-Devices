import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_plot_extra", ROOT / "scripts" / "plot_extra.py")
pe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pe)

OWN = [0.7, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0]


def _audit(d, own=OWN):
    d.mkdir(parents=True)
    (d / "audit.jsonl").write_text("\n".join(
        json.dumps({"round": r, "own_weight": own}) for r in range(1, 31)))


def _fake(root, null_at=None):
    """runs/main/{B,fedavg}_s0-9 and runs/extra/{label}_s0-9 with audits, plus extra/summary.json."""
    for s in range(10):
        for arm in ("superquantile_referee", "fedavg"):
            _audit(root / "main" / f"{arm}_s{s}")
        for label in pe.LABELS:
            _audit(root / "extra" / f"{label}_s{s}")
    worst = {l: [0.5 + 0.01 * i + 0.02 * s for s in range(10)] for i, l in enumerate(pe.LABELS)}
    if null_at is not None:
        worst["fedmgda"][null_at] = None
    summary = {"seeds": list(range(10)), "labels": list(pe.LABELS), "worst": worst,
               "published": {"superquantile_referee": [0.4 + 0.01 * s for s in range(10)],
                             "fedavg": [0.6 + 0.01 * s for s in range(10)]}}
    (root / "extra" / "summary.json").write_text(json.dumps(summary))


def test_device0_share_is_mean_own_weight_of_device_0(tmp_path):
    for s in range(3):
        _audit(tmp_path / f"arm_s{s}")
    assert pe.device0_share([tmp_path / f"arm_s{s}" for s in range(3)]) == pytest.approx(0.7)


def test_writes_both_figures(tmp_path):
    _fake(tmp_path)
    paths = pe.main(["--runs", str(tmp_path), "--out", str(tmp_path / "fig")])
    assert sorted(p.name for p in paths) == sorted(pe.FIGURES)
    assert all(p.exists() and p.stat().st_size > 1000 for p in paths)


def test_failed_run_is_skipped(tmp_path):
    _fake(tmp_path, null_at=3)
    paths = pe.main(["--runs", str(tmp_path), "--out", str(tmp_path / "fig")])
    assert len(paths) == 2 and all(p.stat().st_size > 1000 for p in paths)
