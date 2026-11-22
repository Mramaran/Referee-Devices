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


def test_freeze_sha_decision():
    S = pilot.FREEZE_SUBJECT
    with pytest.raises(SystemExit):
        pilot.find_freeze_sha(["abc feat: something"])
    with pytest.raises(SystemExit, match="exactly one"):
        pilot.find_freeze_sha([f"a {S}", f"b {S}"])
    assert pilot.find_freeze_sha(["x other", f"f1 {S}"]) == "f1"


def test_clean_tree_and_post_freeze_diff_guards():
    with pytest.raises(SystemExit, match="uncommitted"):
        pilot.check_clean_tree(" M referee/mix.py\n")
    pilot.check_clean_tree("")
    with pytest.raises(SystemExit, match="between the freeze commit and HEAD"):
        pilot.check_no_post_freeze_changes("referee/config.py\n")
    pilot.check_no_post_freeze_changes("")


def test_shallow_clone_refused():
    with pytest.raises(SystemExit, match="git fetch --unshallow"):
        pilot.check_not_shallow("true\n")
    pilot.check_not_shallow("false\n")


def test_git_failure_gives_hint(monkeypatch):
    monkeypatch.setattr(pilot, "ROOT", Path("/nonexistent-dir-for-test"))
    with pytest.raises(SystemExit, match="safe.directory"):
        pilot._git("status")


def test_config_guard_ignores_out_dir_but_refuses_changes(tmp_path):
    cfg = pilot.pilot_config(100, "referee", str(tmp_path / "a"))
    d = tmp_path / "r"
    d.mkdir()
    cfg.to_json(d / "config.json")
    pilot.check_existing_run(d, pilot.pilot_config(100, "referee", str(tmp_path / "other")))
    changed = pilot.pilot_config(100, "referee", str(tmp_path / "a"))
    changed.lr = 1e-2
    with pytest.raises(SystemExit, match="lr"):
        pilot.check_existing_run(d, changed)


def test_dir_without_config_is_refused(tmp_path):
    cfg = pilot.pilot_config(100, "referee", str(tmp_path))
    d = tmp_path / "pilot" / "referee_s100"
    d.mkdir(parents=True)
    (d / "metrics.jsonl").write_text("x")
    with pytest.raises(SystemExit, match="without config.json"):
        pilot._prepare_dir(d, cfg)


def _fake_all(out, mutate=None):
    """15 sound fake runs under ``out``; ``mutate(seed, arm, d, cfg)`` may corrupt one."""
    for s in pilot.PILOT_SEEDS:
        for a in pilot.ARMS:
            cfg = pilot.pilot_config(s, a, str(out))
            d = pilot.run_dir_of(cfg)
            d.mkdir(parents=True)
            cfg.to_json(d / "config.json")
            _write_metrics(d, [[1.0 + 0.1 * (a == "uniform")] * 8 for _ in range(cfg.rounds + 1)])
            (d / "metrics.jsonl").write_text("".join(
                json.dumps({"round": i, "test_loss": [1.0 + 0.1 * (a == "uniform")] * 8}) + "\n"
                for i in range(cfg.rounds + 1)))
            (d / "provenance.json").write_text(json.dumps({"freeze_sha": "f1", "head": "h", "dirty": ""}))
            if mutate:
                mutate(s, a, d, cfg)


def _summ(out):
    return pilot.summarize(str(out), {"head": "h", "freeze_sha": "f1", "dirty": ""})


def test_summarize_accepts_sound_runs(tmp_path, capsys):
    _fake_all(tmp_path)
    g = _summ(tmp_path)
    assert g["pass"] is False  # referee 1.0 < uniform 1.1 but ties with trainers-only
    out = capsys.readouterr().out
    assert "GATE: FAIL" in out
    s = json.loads((tmp_path / "pilot" / "summary.json").read_text())
    assert "out_dir" not in s["frozen_config"] and len(s["provenance"]) == 15


def _refused(tmp_path, capsys, mutate, needle):
    _fake_all(tmp_path, mutate)
    with pytest.raises(SystemExit) as e:
        _summ(tmp_path)
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "GATE" not in out and needle in out
    assert not (tmp_path / "pilot" / "summary.json").exists()


def test_summarize_refuses_mismatched_config(tmp_path, capsys):
    def m(s, a, d, cfg):
        if (s, a) == (101, "uniform"):
            cfg.lr = 1e-2
            cfg.to_json(d / "config.json")
    _refused(tmp_path, capsys, m, "['lr']")


def test_summarize_refuses_missing_config(tmp_path, capsys):
    _refused(tmp_path, capsys, lambda s, a, d, c: (d / "config.json").unlink() if s == 100 else None,
             "config.json missing")


def test_summarize_refuses_five_device_rows(tmp_path, capsys):
    def m(s, a, d, cfg):
        if (s, a) == (102, "referee"):
            (d / "metrics.jsonl").write_text("".join(
                json.dumps({"round": i, "test_loss": [1.0] * 5}) + "\n" for i in range(cfg.rounds + 1)))
    _refused(tmp_path, capsys, m, "expected 8")


def test_summarize_refuses_nonfinite_and_bad_round(tmp_path, capsys):
    def m(s, a, d, cfg):
        if (s, a) == (100, "referee"):
            (d / "metrics.jsonl").write_text("".join(
                json.dumps({"round": i, "test_loss": [float("nan")] * 8}) + "\n" for i in range(cfg.rounds + 1)))
    _refused(tmp_path, capsys, m, "non-finite")
    import shutil
    shutil.rmtree(tmp_path)

    def m2(s, a, d, cfg):
        if (s, a) == (100, "referee"):
            (d / "metrics.jsonl").write_text("".join(
                json.dumps({"round": i + 1, "test_loss": [1.0] * 8}) + "\n" for i in range(cfg.rounds + 1)))
    _refused(tmp_path, capsys, m2, "round=1")


def test_summarize_refuses_provenance_problems(tmp_path, capsys):
    def m(s, a, d, cfg):
        if (s, a) == (103, "uniform"):
            (d / "provenance.json").write_text(json.dumps({"freeze_sha": "other", "dirty": ""}))
    _refused(tmp_path, capsys, m, "freeze_sha")
    import shutil
    shutil.rmtree(tmp_path)
    _refused(tmp_path, capsys, lambda s, a, d, c: (d / "provenance.json").unlink() if s == 104 else None,
             "provenance.json missing")
    shutil.rmtree(tmp_path)

    def dirty(s, a, d, cfg):
        (d / "provenance.json").write_text(json.dumps({"freeze_sha": "f1", "dirty": " M referee/x.py"}))
    _refused(tmp_path, capsys, dirty, "dirty tree")


def test_summarize_refuses_wrong_repo_freeze_sha(tmp_path, capsys):
    _fake_all(tmp_path)
    with pytest.raises(SystemExit):
        pilot.summarize(str(tmp_path), {"head": "h", "freeze_sha": "zzz", "dirty": ""})


def test_main_cli_parsing(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(pilot, "run_pilot", lambda *a, **k: seen.update(a=a, k=k))
    monkeypatch.setattr(pilot, "run_pilot", lambda seeds, arms, out, summarize_only=False: seen.update(
        seeds=seeds, arms=arms, out=out, so=summarize_only) or {"pass": False})
    assert pilot.main(["--seeds", "100,101", "--arms", "referee,uniform"]) == {"pass": False}
    assert seen["seeds"] == [100, 101] and seen["arms"] == ["referee", "uniform"] and not seen["so"]
    pilot.main(["--summarize-only"])
    assert seen["so"] is True
    with pytest.raises(SystemExit):
        pilot.main(["--seeds", "abc"])


def test_main_summarize_only_incomplete_exits_nonzero(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "git_guards", lambda: dict(pilot.NO_GIT))
    with pytest.raises(SystemExit) as e:
        pilot.main(["--summarize-only", "--out-dir", str(tmp_path / "empty")])
    assert e.value.code not in (0, None)


def test_main_invalid_seed_and_arm_refused():
    with pytest.raises(SystemExit):
        pilot.main(["--seeds", "5"])
    with pytest.raises(SystemExit):
        pilot.main(["--arms", "bogus"])


def test_out_dir_resolves_against_repo_root():
    assert pilot.resolve_out_dir("runs") == pilot.ROOT / "runs"
    assert pilot.resolve_out_dir("/abs/x") == Path("/abs/x")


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
    assert (tmp_path / "pilot" / "referee_s100" / "provenance.json").exists()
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


def test_stall_run_naming_and_config(tmp_path):
    cfg = stall.stall_config("referee", 200, 128, tmp_path)
    assert cfg.name == "stall/referee_s200_sb128" and cfg.score_batch == 128
    assert (cfg.n_trainers, cfg.n_infer_only, cfg.se_cut, cfg.lam, cfg.tail_frac) == (4, 4, 1.0, 1.0, 0.25)


def test_stall_refuses_bad_arm_and_mismatched_existing_config(tmp_path):
    with pytest.raises(SystemExit):
        stall.main(["--arms", "bogus", "--out-dir", str(tmp_path)])
    cfg = stall.stall_config("referee", 200, 64, tmp_path)
    d = tmp_path / cfg.name
    d.mkdir(parents=True)
    cfg.lr = 1e-2
    cfg.to_json(d / "config.json")
    with pytest.raises(SystemExit, match="lr"):
        stall.main(["--seeds", "200", "--arms", "referee", "--out-dir", str(tmp_path)])


def test_stall_end_to_end_tiny_reports_val_sizes(tmp_path, tiny_factory, monkeypatch, capsys):
    orig = stall.stall_config

    def short(*a, **k):
        c = orig(*a, **k)
        c.rounds, c.infer_quant = 2, "fp32"
        return c

    monkeypatch.setattr(stall, "stall_config", short)
    stall.main(["--seeds", "200", "--arms", "referee", "--out-dir", str(tmp_path)], base_factory=tiny_factory)
    out = capsys.readouterr().out
    assert "effective scoring batch" in out and "max referee no-update share" in out
    assert ("OK at score_batch=64" in out) or ("double score_batch" in out)
