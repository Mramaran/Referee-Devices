import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"_script_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pilot = _load_script("pilot")
stall = _load_script("stall_check")
gate, check_seeds = pilot.gate, pilot.check_seeds


def test_gate_passes_at_four_of_five_in_both():
    r = {"referee": [1, 1, 1, 1, 9], "uniform": [2, 2, 2, 2, 2], "referee_trainers_only": [2, 2, 2, 2, 2]}
    assert gate(r) == {"wins_vs_uniform": 4, "wins_vs_trainers_only": 4, "pass": True}

def test_gate_fails_if_either_comparison_falls_short():
    r = {"referee": [1, 1, 1, 9, 9], "uniform": [2, 2, 2, 2, 2], "referee_trainers_only": [0, 2, 2, 2, 2]}
    assert gate(r)["pass"] is False

def test_ties_are_not_wins():
    r = {"referee": [2] * 5, "uniform": [2] * 5, "referee_trainers_only": [2] * 5}
    assert gate(r)["wins_vs_uniform"] == 0

def test_pilot_refuses_main_seeds():
    with pytest.raises(ValueError): check_seeds([5, 100])


def test_check_seeds_accepts_pilot_and_refuses_dev_seeds():
    check_seeds([100, 104])
    with pytest.raises(ValueError):
        check_seeds([200])


def test_gate_real_arrays_return_plain_types():
    r = {"referee": np.array([1.0, 1.1, 0.9, 1.2, 1.0]), "uniform": np.array([1.5] * 5),
         "referee_trainers_only": np.array([1.05, 1.0, 1.0, 1.0, 1.0])}
    g = gate(r)
    assert g == {"wins_vs_uniform": 5, "wins_vs_trainers_only": 2, "pass": False}
    assert type(g["wins_vs_uniform"]) is int and type(g["pass"]) is bool


def _write_metrics(d, rows):
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.jsonl").write_text("".join(json.dumps({"test_loss": r}) + "\n" for r in rows))


def test_worst_loss_of_uses_last_three_rounds(tmp_path):
    rows = [[9, 9], [1, 2], [3, 1], [2, 5]]
    _write_metrics(tmp_path, rows)
    assert pilot.worst_loss_of(tmp_path) == pytest.approx((2 + 3 + 5) / 3)


def test_run_is_complete(tmp_path):
    cfg = pilot.pilot_config(100, "referee", str(tmp_path))
    d = tmp_path / "x"
    assert not pilot.run_is_complete(d, cfg)
    _write_metrics(d, [[1.0]] * cfg.rounds)
    assert not pilot.run_is_complete(d, cfg)
    _write_metrics(d, [[1.0]] * (cfg.rounds + 1))
    assert pilot.run_is_complete(d, cfg)
    with open(d / "metrics.jsonl", "a") as f:
        f.write("{broken")
    assert not pilot.run_is_complete(d, cfg)


def test_pilot_config_is_frozen_defaults(tmp_path):
    cfg = pilot.pilot_config(101, "uniform", str(tmp_path))
    assert cfg.name == "pilot/uniform_s101" and cfg.n_trainers == 4 and cfg.n_infer_only == 4
    assert (cfg.se_cut, cfg.lam, cfg.tail_frac, cfg.rounds) == (1.0, 1.0, 0.25, 30)


def test_config_mismatch_guard_refuses(tmp_path):
    cfg = pilot.pilot_config(100, "referee", str(tmp_path))
    d = tmp_path / "pilot" / "referee_s100"
    d.mkdir(parents=True)
    other = pilot.pilot_config(100, "referee", str(tmp_path))
    other.lr = 1e-3
    other.to_json(d / "config.json")
    with pytest.raises(SystemExit):
        pilot.check_existing_run(d, cfg)
    cfg.to_json(d / "config.json")
    pilot.check_existing_run(d, cfg)


def test_git_guards_refuse():
    with pytest.raises(SystemExit):
        pilot.check_freeze_commit(["feat: something"])
    pilot.check_freeze_commit(["x", pilot.FREEZE_SUBJECT])
    with pytest.raises(SystemExit):
        pilot.check_clean_tree(" M referee/mix.py\n")
    pilot.check_clean_tree("")


@pytest.fixture
def short_pilot(monkeypatch):
    orig = pilot.pilot_config

    def short(seed, arm, out_dir="runs"):
        c = orig(seed, arm, out_dir)
        c.rounds = 2
        c.infer_quant = "fp32"
        return c

    monkeypatch.setattr(pilot, "pilot_config", short)


def test_run_pilot_end_to_end_and_skips_complete(tmp_path, tiny_factory, short_pilot, monkeypatch):
    out = str(tmp_path)
    g = pilot.run_pilot(pilot.PILOT_SEEDS, pilot.ARMS, out, base_factory=tiny_factory, git_checks=False)
    assert set(g) == {"wins_vs_uniform", "wins_vs_trainers_only", "pass"}
    s = json.loads((tmp_path / "pilot" / "summary.json").read_text())
    assert set(s["worst_loss"]) == set(pilot.ARMS) and len(s["worst_loss"]["referee"]) == 5
    assert s["gate"] == g and "head" in s and "frozen_config" in s
    assert "name" not in s["frozen_config"]

    calls = []
    monkeypatch.setattr(pilot, "_run", lambda *a, **k: calls.append(a))
    pilot.run_pilot(pilot.PILOT_SEEDS, pilot.ARMS, out, base_factory=tiny_factory, git_checks=False)
    assert calls == []


def test_incomplete_run_reruns_and_partial_gives_no_gate(tmp_path, tiny_factory, short_pilot, capsys):
    out = str(tmp_path)
    r = pilot.run_pilot([100], ["referee"], out, base_factory=tiny_factory, git_checks=False)
    assert r is None
    assert "GATE" not in capsys.readouterr().out
    m = tmp_path / "pilot" / "referee_s100" / "metrics.jsonl"
    lines = m.read_text().splitlines()
    m.write_text("\n".join(lines[:-1]) + "\n")
    pilot.run_pilot([100], ["referee"], out, base_factory=tiny_factory, git_checks=False)
    assert "incomplete" in capsys.readouterr().out
    assert len(m.read_text().splitlines()) == 3


def test_stall_check_refuses_pilot_seed(tmp_path):
    with pytest.raises(SystemExit):
        stall.main(["--seeds", "100", "--out-dir", str(tmp_path)])


def test_no_update_share(tmp_path):
    (tmp_path / "audit.jsonl").write_text(
        "".join(json.dumps({"round": i, "no_update": b}) + "\n" for i, b in enumerate([True, False, False, True])))
    assert stall.no_update_share(tmp_path) == 0.5
