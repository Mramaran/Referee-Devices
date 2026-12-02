import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_bakeoff", ROOT / "scripts" / "bakeoff.py")
bakeoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bakeoff)


def test_config_matches_the_pilots_frozen_settings():
    c = bakeoff.bakeoff_config(200, "superquantile", "runs")
    assert (c.name, c.n_trainers, c.n_infer_only, c.rounds, c.lr, c.score_batch, c.infer_quant) == \
        ("bakeoff/superquantile_s200", 4, 4, 30, 1e-4, 256, "4bit")
    assert (c.lam, c.tail_frac, c.se_cut) == (1.0, 0.25, 1.0)

@pytest.mark.parametrize("a,b,u,chosen,n,warn", [
    ([0.50, 0.50], [0.40, 0.45], [0.60, 0.60], "superquantile_referee", 2, False),
    ([0.50, 0.50], [0.40, 0.55], [0.60, 0.60], "superquantile", 1, False),     # split -> A
    ([0.50, 0.50], [0.50, 0.40], [0.60, 0.60], "superquantile", 1, False),     # tie on one -> A
    ([0.50, 0.50], [0.40, 0.45], [0.30, 0.30], "superquantile_referee", 2, True),
    ([0.50, 0.50], [0.60, 0.60], [0.45, 0.55], "superquantile", 0, False),
])
def test_selection_rule(a, b, u, chosen, n, warn):
    out = bakeoff.choose({"superquantile": a, "superquantile_referee": b, "uniform": u})
    assert (out["chosen"], out["b_lower_on"], out["worse_than_uniform_on_both"]) == (chosen, n, warn)

def test_non_finite_loss_is_refused():
    with pytest.raises(SystemExit, match="superquantile_referee"):
        bakeoff.choose({"superquantile": [0.5, 0.5], "superquantile_referee": [0.4, float("nan")],
                        "uniform": [0.6, 0.6]})

def _fake_run(out, seed, arm, loss, **change):
    cfg = bakeoff.bakeoff_config(seed, arm, out)
    d = Path(cfg.out_dir) / cfg.name
    d.mkdir(parents=True)
    conf = json.loads(json.dumps(cfg.__dict__)); conf.update(change)
    (d / "config.json").write_text(json.dumps(conf))
    (d / "metrics.jsonl").write_text("\n".join(
        json.dumps({"round": r, "test_loss": [loss, loss / 2], "test_acc": [0.5, 0.5]})
        for r in range(cfg.rounds + 1)))

def test_main_summarises_finished_runs_without_running(tmp_path, monkeypatch, capsys):
    import referee.engine as engine
    monkeypatch.setattr(engine, "run", lambda *a, **k: pytest.fail("must not run"))
    for s in (200, 201):
        for arm, loss in (("superquantile", 0.5), ("superquantile_referee", 0.4), ("uniform", 0.6)):
            _fake_run(tmp_path, s, arm, loss)
    out = bakeoff.main(["--out-dir", str(tmp_path)])
    assert out["choice"]["chosen"] == "superquantile_referee"
    assert out["worst"]["superquantile"] == [0.5, 0.5]
    assert json.loads((tmp_path / "bakeoff" / "summary.json").read_text())["choice"] == out["choice"]
    assert "chosen: superquantile_referee" in capsys.readouterr().out

def test_main_refuses_other_seeds_and_changed_settings(tmp_path):
    with pytest.raises(SystemExit, match="dev seeds"):
        bakeoff.main(["--seeds", "100", "--out-dir", str(tmp_path)])
    _fake_run(tmp_path, 200, "superquantile", 0.5, lr=5e-4)
    with pytest.raises(SystemExit, match="differs"):
        bakeoff.main(["--out-dir", str(tmp_path)])

def test_main_never_chooses_from_duplicate_or_missing_seeds(tmp_path, monkeypatch):
    import referee.engine as engine
    monkeypatch.setattr(engine, "run", lambda *a, **k: pytest.fail("must not run"))
    for s in (200, 201):
        for arm, loss in (("superquantile", 0.5), ("superquantile_referee", 0.4), ("uniform", 0.6)):
            _fake_run(tmp_path, s, arm, loss)
    with pytest.raises(SystemExit, match="twice"):
        bakeoff.main(["--seeds", "200,200", "--out-dir", str(tmp_path)])
    out = bakeoff.main(["--seeds", "201", "--out-dir", str(tmp_path)])
    assert out["choice"] is None
    assert not (tmp_path / "bakeoff" / "summary.json").exists()
