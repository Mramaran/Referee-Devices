import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_plot_main", ROOT / "scripts" / "plot_main.py")
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)


def _run(out, seed, arm, loss, owner_w):
    d = Path(out) / "main" / f"{arm}_s{seed}"
    d.mkdir(parents=True)
    (d / "metrics.jsonl").write_text("\n".join(
        json.dumps({"round": r, "test_loss": [loss + r * 0.0] + [loss / 2] * 7, "test_acc": [0.9] * 8})
        for r in range(31)))
    (d / "audit.jsonl").write_text("\n".join(
        json.dumps({"round": r, "own_weight": owner_w + [0.0] * 4}) for r in range(1, 31)))


def _all(out):
    for s in range(10):
        for arm in pm.ARMS:
            loss = {"superquantile_referee": 0.4, "uniform": 0.5}.get(arm, 0.6)
            _run(out, s, arm, loss, [0.4, 0.2, 0.2, 0.2])


def test_loads_paired_tables_and_shares(tmp_path):
    _all(tmp_path)
    data = pm.load(tmp_path)
    assert data["worst"]["uniform"].shape == (10,)
    np.testing.assert_allclose(data["worst"]["uniform"], 0.5)
    assert data["curve"]["fedavg"].shape == (31,)
    np.testing.assert_allclose(data["share"]["superquantile_referee"], [0.4, 0.2, 0.2, 0.2])


def test_writes_every_figure(tmp_path):
    _all(tmp_path)
    paths = pm.main(["--runs", str(tmp_path), "--out", str(tmp_path / "fig")])
    assert sorted(p.name for p in paths) == sorted(pm.FIGURES)
    assert all(p.stat().st_size > 1000 for p in paths)
