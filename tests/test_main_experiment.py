import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_main_experiment", ROOT / "scripts" / "main_experiment.py")
mx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mx)


def test_config_matches_the_pilots_frozen_settings():
    assert mx.ARMS == ("superquantile_referee", "uniform", "fedavg", "referee_trainers_only",
                       "superquantile")
    assert mx.SEEDS == tuple(range(10))
    c = mx.main_config(3, "fedavg", "runs")
    assert (c.name, c.seed, c.arm, c.n_trainers, c.n_infer_only, c.rounds, c.lr, c.score_batch,
            c.infer_quant) == ("main/fedavg_s3", 3, "fedavg", 4, 4, 30, 1e-4, 256, "4bit")
    assert (c.lam, c.tail_frac, c.se_cut) == (1.0, 0.25, 1.0)


@pytest.mark.parametrize("seeds,msg", [("200", "main seeds"), ("100", "main seeds"),
                                       ("3,3", "twice"), ("", "no seeds")])
def test_refuses_seeds_outside_0_to_9_and_duplicates(tmp_path, seeds, msg):
    with pytest.raises(SystemExit, match=msg):
        mx.main(["--seeds", seeds, "--out-dir", str(tmp_path)], git_checks=False)


def test_dirty_tree_is_refused():
    with pytest.raises(SystemExit, match="uncommitted"):
        mx.check_clean_tree(" M referee/mix.py\n")
    mx.check_clean_tree("")


def _fake_run(out, seed, arm, loss, acc=0.8, head="abc123", dirty="", gpu="RTX", split="h1", **change):
    cfg = mx.main_config(seed, arm, out)
    d = Path(cfg.out_dir) / cfg.name
    d.mkdir(parents=True)
    conf = json.loads(json.dumps(cfg.__dict__)); conf.update(change)
    (d / "config.json").write_text(json.dumps(conf))
    (d / "metrics.jsonl").write_text("\n".join(
        json.dumps({"round": r, "test_loss": [loss] + [loss / 2] * 7, "test_acc": [acc] * 8})
        for r in range(cfg.rounds + 1)))
    (d / "data.json").write_text(json.dumps({"split_hashes": [split], "token_fingerprints": ["t"],
                                             "dataset": "ag_news"}))
    (d / "provenance.json").write_text(json.dumps({"head": head, "dirty": dirty, "gpu": gpu,
                                                   "torch": "2.15.0"}))


LOSS = {"superquantile_referee": 0.40, "uniform": 0.50, "fedavg": 0.60,
        "referee_trainers_only": 0.45, "superquantile": 0.55}


def _all_runs(out, **kw):
    for s in range(10):
        for arm in mx.ARMS:
            loss = LOSS[arm] + (0.2 if (arm == "superquantile_referee" and s == 9) else 0.0)
            acc = 0.80 if arm == "superquantile_referee" else 0.81
            _fake_run(out, s, arm, loss, acc=acc, **kw)


def test_run_skips_finished_runs(tmp_path, monkeypatch, capsys):
    import referee.engine as engine
    monkeypatch.setattr(engine, "run", lambda *a, **k: pytest.fail("must not run"))
    for arm in mx.ARMS:
        _fake_run(tmp_path, 0, arm, LOSS[arm])
    mx.main(["--seeds", "0", "--out-dir", str(tmp_path)], git_checks=False)
    assert capsys.readouterr().out.count("skip (complete)") == len(mx.ARMS)


def test_run_refuses_a_run_dir_with_other_settings(tmp_path, monkeypatch):
    import referee.engine as engine
    monkeypatch.setattr(engine, "run", lambda *a, **k: pytest.fail("must not run"))
    _fake_run(tmp_path, 0, "uniform", 0.5, score_batch=64)
    with pytest.raises(SystemExit, match="differs"):
        mx.main(["--seeds", "0", "--out-dir", str(tmp_path)], git_checks=False)


def test_summary_reports_paired_wins_and_accuracy(tmp_path, capsys):
    _all_runs(tmp_path)
    out = mx.summarize(tmp_path)
    assert out["wins"] == {"uniform": 9, "fedavg": 9, "referee_trainers_only": 9, "superquantile": 9}
    assert out["worst"]["uniform"] == [0.5] * 10
    assert out["accuracy_gap_vs_fedavg_points"] == pytest.approx(-1.0)
    saved = json.loads((tmp_path / "main" / "summary.json").read_text())
    assert saved["wins"] == out["wins"] and saved["head"] == "abc123"
    assert "B lower than uniform on 9 of 10 seeds" in capsys.readouterr().out


def test_summary_waits_for_missing_runs(tmp_path, capsys):
    _all_runs(tmp_path)
    shutil.rmtree(tmp_path / "main" / "fedavg_s7")
    assert mx.summarize(tmp_path) is None
    assert "fedavg_s7" in capsys.readouterr().out


@pytest.mark.parametrize("bad,match", [
    (dict(head="other"), "different commits"),
    (dict(dirty=" M referee/mix.py"), "dirty"),
    (dict(split="h2"), "split_hashes"),
    (dict(gpu="A100"), "gpu"),
])
def test_summary_refuses_unsound_runs(tmp_path, bad, match, capsys):
    _all_runs(tmp_path)
    shutil.rmtree(tmp_path / "main" / "uniform_s4")
    _fake_run(tmp_path, 4, "uniform", 0.5, **bad)
    with pytest.raises(SystemExit):
        mx.summarize(tmp_path)
    assert match in capsys.readouterr().out


def test_one_seed_runs_end_to_end_with_provenance(tmp_path, tiny_factory, monkeypatch):
    monkeypatch.setattr(mx, "SETTINGS", {**mx.SETTINGS, "rounds": 2, "infer_quant": "fp32"})
    mx.main(["--seeds", "0", "--out-dir", str(tmp_path)], base_factory=tiny_factory, git_checks=False)
    for arm in mx.ARMS:
        d = tmp_path / "main" / f"{arm}_s0"
        cfg = mx.main_config(0, arm, tmp_path)
        assert mx.pilot.run_is_complete(d, cfg)
        assert "gpu" in json.loads((d / "provenance.json").read_text())
