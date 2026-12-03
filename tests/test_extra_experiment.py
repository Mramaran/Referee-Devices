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


# --- Task 8: main-seed runs, canary, refusals, per-arm redo ---------------------------------

LIBS = {"torch": "2.5.1", "transformers": "4.46.3", "peft": "0.13.2", "bitsandbytes": "0.44.1",
        "scipy": "1.14.1"}
NOW = {"hostname": "H", "gpu": "RTX", **LIBS}
PUBLISHED_LOSS = {"superquantile_referee": 0.40, "uniform": 0.50, "fedavg": 0.60,
                  "referee_trainers_only": 0.45, "superquantile": 0.55}


def _data_json(d, split="h1"):
    (Path(d) / "data.json").write_text(json.dumps({"split_hashes": [split] * 8, "token_fingerprints": ["t"] * 8,
                                                   "dataset": {"name": "ag_news"}}))


def _published(out, seeds, hostname="H", gpu="RTX", head=ex.PUBLISHED_HEAD, split="h1", losses=None):
    """The five published runs/main/<arm>_s<seed>/ folders per seed, as main_experiment leaves them."""
    losses = losses or PUBLISHED_LOSS
    for s in seeds:
        for arm in ex.mx.ARMS:
            cfg = ex.mx.main_config(s, arm, out)
            d = Path(cfg.out_dir) / cfg.name
            _write_metrics(d, cfg, losses[arm])
            _data_json(d, split)
            (d / "provenance.json").write_text(json.dumps(
                {"head": head, "freeze_sha": head, "dirty": "", "hostname": hostname, "python": "3.11.9",
                 **LIBS, "numpy": "1.26.4", "datasets": "3.1.0", "flwr": "1.13.1", "gpu": gpu}))


def fake_run(cfg, base_factory=None):
    d = Path(cfg.out_dir) / cfg.name
    _write_metrics(d, cfg, 0.5)
    _data_json(d)


@pytest.fixture
def mu_file(tmp_path):
    p = tmp_path / "fedprox_mu.json"
    p.write_text('{"chosen_mu": 0.1}')
    return p


def _recording(monkeypatch):
    seen = []
    def run(cfg, base_factory=None):
        seen.append(cfg.name); fake_run(cfg, base_factory)
    monkeypatch.setattr("referee.engine.run", run)
    return seen


def test_machine_keys():
    assert ex.MACHINE_KEYS == ("hostname", "gpu", "torch", "transformers", "peft", "bitsandbytes", "scipy")


def test_plan_order_and_canary():
    names = [c.name for c in ex.plan_for([5, 6], "runs", 0.1)]
    assert names[:2] == ["extra/canary_superquantile_referee_s5", "extra/canary_fedavg_s5"]
    assert names[2:6] == [f"extra/{l}_s5" for l in ex.LABELS] and len(names) == 10
    assert not any("canary" in c.name for c in ex.plan_for([6, 7], "runs", 0.1))      # Review Focus 5
    names = [c.name for c in ex.plan_for([1, 0, 5], "runs", 0.1)]
    assert names[:4] == ["extra/canary_superquantile_referee_s0", "extra/canary_fedavg_s0",
                         "extra/canary_superquantile_referee_s5", "extra/canary_fedavg_s5"]
    assert names[4:8] == [f"extra/{l}_s1" for l in ex.LABELS] and len(names) == 16
    assert [c.mu for c in ex.plan_for([6], "runs", 0.1) if c.arm == "fedprox"] == [0.1]


@pytest.mark.parametrize("seeds,msg", [("200", "main seeds"), ("3,3", "twice"), ("", "no seeds")])
def test_refuses_bad_seeds(tmp_path, monkeypatch, mu_file, seeds, msg):
    _published(tmp_path, range(10))
    monkeypatch.setattr("referee.engine.run", lambda *a, **k: pytest.fail("must not run"))
    with pytest.raises(SystemExit, match=msg):
        ex.main(["--seeds", seeds, "--out-dir", str(tmp_path)], git_checks=False, mu_file=mu_file)
    assert not (tmp_path / "extra").exists()


def test_refuses_mixed_modes(tmp_path, mu_file):
    for argv, msg in ((["--dev-grid", "--seeds", "5"], "no seeds"), (["--redo-arm", "fedmgda"], "--seeds"),
                      ([], "one of"), (["--dev-grid", "--summarize-only"], "one of")):
        with pytest.raises(SystemExit, match=msg):
            ex.main(argv + ["--out-dir", str(tmp_path)], git_checks=False, mu_file=mu_file)


def test_refuses_without_mu_file(tmp_path):
    _published(tmp_path, [5])
    with pytest.raises(SystemExit, match="dev grid"):
        ex.run_seeds([5], tmp_path, git_checks=False, mu_file=tmp_path / "none.json", now=NOW)


def test_machine_check(tmp_path):
    _published(tmp_path, [0], hostname="NIRMAL"); _published(tmp_path, [5])
    assert ex.machine_problems(5, tmp_path, NOW) == []
    assert any("hostname" in m for m in ex.machine_problems(0, tmp_path, NOW))
    assert any("not complete" in m for m in ex.machine_problems(6, tmp_path, NOW))
    assert any("torch" in m for m in ex.machine_problems(5, tmp_path, {**NOW, "torch": "9.9"}))
    assert any("gpu" in m for m in ex.machine_problems(5, tmp_path, {**NOW, "gpu": "cpu"}))
    (tmp_path / "main" / "fedavg_s5" / "provenance.json").unlink()
    assert any("provenance.json" in m for m in ex.machine_problems(5, tmp_path, NOW))


def test_only_the_requested_seeds_need_published_runs(tmp_path, monkeypatch, mu_file):   # Review Focus 5
    _published(tmp_path, [1, 2]); monkeypatch.setattr("referee.engine.run", fake_run)
    ex.run_seeds([1, 2], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)
    assert len(list((tmp_path / "extra").iterdir())) == 8


def test_teammate_seeds_run_with_their_canary(tmp_path, monkeypatch, mu_file):           # Review Focus 5
    _published(tmp_path, [0, 1, 2, 3, 4], hostname="NIRMAL")
    seen = _recording(monkeypatch)
    ex.run_seeds([0, 1, 2, 3, 4], tmp_path, git_checks=False, mu_file=mu_file, now={**NOW, "hostname": "NIRMAL"})
    assert seen[:2] == ["extra/canary_superquantile_referee_s0", "extra/canary_fedavg_s0"] and len(seen) == 22


def test_refuses_seed_from_another_machine_before_any_run(tmp_path, monkeypatch, mu_file):
    _published(tmp_path, [5]); _published(tmp_path, [0], hostname="NIRMAL")
    monkeypatch.setattr("referee.engine.run", lambda *a, **k: pytest.fail("must not run"))
    with pytest.raises(SystemExit, match="seed 0"):
        ex.run_seeds([5, 0], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)


def test_machine_refusal_lists_every_problem(tmp_path, monkeypatch, mu_file):
    _published(tmp_path, [0], hostname="NIRMAL"); _published(tmp_path, [5], gpu="GTX")
    monkeypatch.setattr("referee.engine.run", lambda *a, **k: pytest.fail("must not run"))
    with pytest.raises(SystemExit) as e:
        ex.run_seeds([0, 5, 7], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)
    msg = str(e.value)
    assert "seed 0" in msg and "hostname" in msg and "seed 5" in msg and "gpu" in msg and "seed 7" in msg
    assert not (tmp_path / "extra").exists()


def test_skips_complete_and_refuses_changed_config(tmp_path, monkeypatch, mu_file):
    _published(tmp_path, [6])
    seen = _recording(monkeypatch)
    ex.run_seeds([6], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)
    assert seen == [f"extra/{l}_s6" for l in ex.LABELS]
    seen.clear()
    ex.run_seeds([6], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)
    assert seen == []                                        # every run complete -> skipped
    # an interrupted run restarts; the others stay skipped
    p = tmp_path / "extra" / "fedmgda_s6" / "metrics.jsonl"
    p.write_text("\n".join(p.read_text().splitlines()[:5]))
    ex.run_seeds([6], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)
    assert seen == ["extra/fedmgda_s6"]
    seen.clear()
    cp = tmp_path / "extra" / "vote_referee_s6" / "config.json"
    conf = json.loads(cp.read_text()); conf["lr"] = 2e-4; cp.write_text(json.dumps(conf))
    p.write_text("")                                         # an incomplete run exists too: still nothing runs
    with pytest.raises(SystemExit, match="differs"):
        ex.run_seeds([6], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)
    assert seen == []


def test_new_runs_get_provenance(tmp_path, monkeypatch, mu_file):
    _published(tmp_path, [5])
    def run(cfg, base_factory=None):                          # provenance is written before the run starts
        assert (Path(cfg.out_dir) / cfg.name / "provenance.json").exists()
        fake_run(cfg, base_factory)
    monkeypatch.setattr("referee.engine.run", run)
    ex.run_seeds([5], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)
    folders = sorted((tmp_path / "extra").iterdir())
    assert len(folders) == 6
    for d in folders:
        prov = json.loads((d / "provenance.json").read_text())
        assert {"head", "dirty", "hostname", "gpu"} <= set(prov)
        assert prov["dirty"] == "" and all(k in prov for k in ex.MACHINE_KEYS)
    assert json.loads((tmp_path / "extra" / "fedprox_s5" / "config.json").read_text())["mu"] == 0.1


def test_dirty_tree_is_refused():
    with pytest.raises(SystemExit, match="uncommitted"):
        ex.mx.check_clean_tree(" M referee/mix.py\n")
    assert "docs/midway/fedprox_mu.json" in ex.GUARDED_PATHS and "scripts/extra_experiment.py" in ex.GUARDED_PATHS


def test_redo_arm_moves_folders_and_keeps_them(tmp_path, monkeypatch, mu_file):
    _published(tmp_path, [5])
    seen = _recording(monkeypatch)
    ex.run_seeds([5], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)
    old_metrics = (tmp_path / "extra" / "fedmgda_s5" / "metrics.jsonl").read_text()
    moved = ex.redo_arm("fedmgda", [5], tmp_path, "aaaaaaa1234")
    void = tmp_path / "extra_void" / "fedmgda_s5__aaaaaaa"
    assert moved == [void]
    assert not (tmp_path / "extra" / "fedmgda_s5").exists()
    assert (void / "metrics.jsonl").read_text() == old_metrics and (void / "config.json").exists()
    assert (tmp_path / "extra" / "vote_referee_s5").exists()            # other arms untouched
    # rerun the arm, then a second redo with the same old head must not overwrite the void folder
    seen.clear()
    ex.run_seeds([5], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)
    assert seen == ["extra/fedmgda_s5"]
    (void / "marker").write_text("x")
    with pytest.raises(SystemExit, match="already"):
        ex.redo_arm("fedmgda", [5], tmp_path, "aaaaaaa1234")
    assert (void / "marker").exists() and (tmp_path / "extra" / "fedmgda_s5").exists()
    for bad in ("canary", "nope"):
        with pytest.raises(SystemExit, match="label"):
            ex.redo_arm(bad, [5], tmp_path, "aaaaaaa1234")


def _set_heads(out, label, seeds, head):
    for s in seeds:
        p = Path(out) / "extra" / f"{label}_s{s}" / "provenance.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), "head": head}))


def _golden(monkeypatch, returncode):
    calls = []
    def run(args, **kw):
        calls.append((list(args), kw.get("cwd")))
        return ex.subprocess.CompletedProcess(args, returncode)
    monkeypatch.setattr(ex.subprocess, "run", run)
    return calls


def test_main_redo_arm(tmp_path, monkeypatch, mu_file):
    _published(tmp_path, [5, 6])
    seen = _recording(monkeypatch)
    ex.run_seeds([5, 6], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)
    _set_heads(tmp_path, "fedmgda", [5, 6], "aaaaaaa1234")
    monkeypatch.setattr(ex, "_current_head", lambda: "bbbbbbb5678")
    monkeypatch.setattr(ex.pilot, "collect_provenance", lambda info: {**info, **NOW})
    calls = _golden(monkeypatch, 0)
    seen.clear()
    ex.main(["--redo-arm", "fedmgda", "--seeds", "5,6", "--out-dir", str(tmp_path)],
            git_checks=False, mu_file=mu_file)
    assert calls == [([ex.sys.executable, "-m", "pytest", "tests/test_golden.py", "-q"], ex.ROOT)]
    assert seen == ["extra/fedmgda_s5", "extra/fedmgda_s6"]           # other arms skipped as complete
    assert sorted(p.name for p in (tmp_path / "extra_void").iterdir()) == \
        ["fedmgda_s5__aaaaaaa", "fedmgda_s6__aaaaaaa"]


def test_main_redo_arm_refuses_when_golden_fails(tmp_path, monkeypatch, mu_file):
    _published(tmp_path, [5])
    seen = _recording(monkeypatch)
    ex.run_seeds([5], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)
    _set_heads(tmp_path, "fedmgda", [5], "aaaaaaa1234")
    monkeypatch.setattr(ex, "_current_head", lambda: "bbbbbbb5678")
    monkeypatch.setattr(ex.pilot, "collect_provenance", lambda info: {**info, **NOW})
    _golden(monkeypatch, 1)
    seen.clear()
    with pytest.raises(SystemExit, match="golden"):
        ex.main(["--redo-arm", "fedmgda", "--seeds", "5", "--out-dir", str(tmp_path)],
                git_checks=False, mu_file=mu_file)
    assert seen == [] and not (tmp_path / "extra_void").exists() and (tmp_path / "extra" / "fedmgda_s5").exists()


def test_main_redo_arm_refuses_when_nothing_changed(tmp_path, monkeypatch, mu_file):
    _published(tmp_path, [5])
    seen = _recording(monkeypatch)
    ex.run_seeds([5], tmp_path, git_checks=False, mu_file=mu_file, now=NOW)
    _set_heads(tmp_path, "fedmgda", [5], "aaaaaaa1234")
    monkeypatch.setattr(ex, "_current_head", lambda: "aaaaaaa1234")
    monkeypatch.setattr(ex.pilot, "collect_provenance", lambda info: {**info, **NOW})
    _golden(monkeypatch, 0)
    seen.clear()
    with pytest.raises(SystemExit, match="nothing changed"):
        ex.main(["--redo-arm", "fedmgda", "--seeds", "5", "--out-dir", str(tmp_path)],
                git_checks=False, mu_file=mu_file)
    assert seen == [] and not (tmp_path / "extra_void").exists()


def test_main_redo_arm_refuses_bad_label_and_missing_runs(tmp_path, monkeypatch, mu_file):
    _published(tmp_path, [5])
    monkeypatch.setattr("referee.engine.run", lambda *a, **k: pytest.fail("must not run"))
    monkeypatch.setattr(ex, "_current_head", lambda: "bbbbbbb5678")
    monkeypatch.setattr(ex.pilot, "collect_provenance", lambda info: {**info, **NOW})
    _golden(monkeypatch, 0)
    with pytest.raises(SystemExit, match="label"):
        ex.main(["--redo-arm", "canary", "--seeds", "5", "--out-dir", str(tmp_path)], git_checks=False, mu_file=mu_file)
    with pytest.raises(SystemExit, match="no runs"):
        ex.main(["--redo-arm", "fedmgda", "--seeds", "5", "--out-dir", str(tmp_path)], git_checks=False, mu_file=mu_file)


def test_main_dev_grid_resolves_out_dir(tmp_path, monkeypatch):
    got = []
    monkeypatch.setattr(ex, "run_dev_grid", lambda out, bf=None, gc=True: got.append((out, gc)) or {})
    ex.main(["--dev-grid", "--out-dir", str(tmp_path)], git_checks=False)
    ex.main(["--dev-grid", "--out-dir", "runs"], git_checks=False)
    assert got == [(tmp_path, False), (ex.ROOT / "runs", False)]
