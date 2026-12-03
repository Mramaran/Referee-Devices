import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_extra_experiment", ROOT / "scripts" / "extra_experiment.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)


def _write_metrics(d, cfg, loss):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    cfg.to_json(d / "config.json")
    (d / "metrics.jsonl").write_text("\n".join(
        json.dumps({"round": r, "test_loss": [loss] * 8, "test_acc": [0.8] * 8})
        for r in range(31)))


def test_configs():
    c = ex.extra_config("sb64", 3, "runs")
    assert (c.name, c.arm, c.score_batch, c.mu) == ("extra/sb64_s3", "superquantile_referee", 64, 0.0)
    for label in ("vote_referee", "fedmgda"):
        c = ex.extra_config(label, 3, "runs")
        assert (c.name, c.arm, c.score_batch) == (f"extra/{label}_s3", label, 256)
    c = ex.extra_config("fedprox", 3, "runs", mu=0.1)
    assert (c.arm, c.mu, c.score_batch) == ("fedprox", 0.1, 256)
    with pytest.raises(SystemExit, match="mu"):
        ex.extra_config("fedprox", 3, "runs")
    base = ex.pilot.cfg_dict(ex.mx.main_config(3, "fedavg", "runs"))
    can = ex.pilot.cfg_dict(ex.canary_config("fedavg", 3, "runs"))
    assert can.pop("name") == "extra/canary_fedavg_s3" and base.pop("name") and can == base
    d = ex.dev_config(0.01, 200, "runs")
    assert (d.name, d.arm, d.mu, d.seed) == ("extra_dev/fedprox_mu0.01_s200", "fedprox", 0.01, 200)
    # every new config equals the main config except in the declared keys
    for label, keys in (("sb64", ["name", "score_batch"]), ("vote_referee", ["arm", "name"]),
                        ("fedmgda", ["arm", "name"])):
        assert ex.pilot.diff_keys(ex.pilot.cfg_dict(ex.extra_config(label, 3, "runs")),
                                  ex.pilot.cfg_dict(ex.mx.main_config(3, "superquantile_referee", "runs"))) == keys


def test_choose_mu():
    assert ex.choose_mu({0.01: [0.5, 0.5], 0.1: [0.4, 0.5], 1.0: [0.6, 0.6]}) == 0.1
    assert ex.choose_mu({0.01: [0.4, 0.5], 0.1: [0.5, 0.4], 1.0: [0.6, 0.6]}) == 0.01   # tie -> smaller
    for bad in ({0.01: [0.5, 0.5], 0.1: [0.4, 0.5]},                     # a grid value missing
                {0.01: [0.5], 0.1: [0.4, 0.5], 1.0: [0.6, 0.6]},          # a seed missing
                {0.01: [0.5, float("nan")], 0.1: [0.4, 0.5], 1.0: [0.6, 0.6]}):
        with pytest.raises(SystemExit, match="refusing to choose"):
            ex.choose_mu(bad)


@pytest.mark.parametrize("text", ["", "{", '{"chosen_mu": 0.5}', '{"chosen_mu": "0.1"}', '{"mu": 0.1}'])
def test_read_mu_refuses_bad_files(tmp_path, text):
    p = tmp_path / "mu.json"; p.write_text(text)
    with pytest.raises(SystemExit, match="fedprox_mu|mu"):
        ex.read_mu(p)


def test_read_mu(tmp_path):
    p = tmp_path / "mu.json"; p.write_text('{"chosen_mu": 0.1}')
    assert ex.read_mu(p) == 0.1
    with pytest.raises(SystemExit, match="dev grid"):
        ex.read_mu(tmp_path / "missing.json")


def test_dev_grid_runs_six_and_writes_the_choice(tmp_path, monkeypatch):
    seen = []
    def fake_run(cfg, base_factory=None):       # worst loss = mu-dependent constant
        seen.append(cfg.name); _write_metrics(Path(cfg.out_dir) / cfg.name, cfg, {0.01: 0.5, 0.1: 0.3, 1.0: 0.6}[cfg.mu])
    monkeypatch.setattr("referee.engine.run", fake_run)
    out = ex.run_dev_grid(tmp_path, git_checks=False)
    assert len(seen) == 6 and out["chosen_mu"] == 0.1
    saved = json.loads((tmp_path / "extra_dev" / "summary.json").read_text())
    assert saved["chosen_mu"] == 0.1 and saved["grid"] == [0.01, 0.1, 1.0] and saved["seeds"] == [200, 201]
    seen.clear(); ex.run_dev_grid(tmp_path, git_checks=False); assert seen == []     # all skipped
