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
    """Stub the same-machine golden check: no differences when returncode is 0."""
    calls = []
    def check():
        calls.append("golden")
        return [] if returncode == 0 else ["fedavg: the trace differs from 8fb6017's"]
    monkeypatch.setattr(ex, "_golden_check", check)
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
    assert calls == ["golden"]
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


# --- Task 9: the summary ----------------------------------------------------------------------

EXTRA_LOSS = {"sb64": 0.45, "vote_referee": 0.50, "fedmgda": 0.35, "fedprox": 0.55}


def _extra_prov(d, head="new1", hostname="H"):
    (Path(d) / "provenance.json").write_text(json.dumps(
        {"head": head, "freeze_sha": head, "dirty": "", "hostname": hostname, "python": "3.11.9",
         **LIBS, "numpy": "1.26.4", "datasets": "3.1.0", "flwr": "1.13.1", "gpu": "RTX"}))


def _extra(out, losses=EXTRA_LOSS, head="new1", mu=0.1):
    """All 40 runs/extra/<label>_s<seed>/ folders and the 4 canaries, as run_seeds leaves them."""
    for s in ex.mx.SEEDS:
        for label in ex.LABELS:
            cfg = ex.extra_config(label, s, out, mu=mu)
            d = Path(cfg.out_dir) / cfg.name
            _write_metrics(d, cfg, losses[label]); _data_json(d); _extra_prov(d, head)
            recs = []
            for r in range(1, 31):
                rec = {"round": r, "w": [0.25] * 4}
                if label == "vote_referee":
                    rec["forced"] = r <= 2
                if label == "fedmgda":
                    rec.update(update_norm=1.0, median_norm=2.0)
                recs.append(json.dumps(rec))
            (d / "audit.jsonl").write_text("\n".join(recs))
    for s in ex.CANARY_SEEDS:
        for arm in ex.CANARY_ARMS:
            cfg = ex.canary_config(arm, s, out)
            d = Path(cfg.out_dir) / cfg.name
            _write_metrics(d, cfg, PUBLISHED_LOSS[arm]); _data_json(d); _extra_prov(d, head)


@pytest.fixture
def full(tmp_path):
    _published(tmp_path, range(10)); _extra(tmp_path)
    return tmp_path


def test_summary_numbers(full, mu_file):
    tmp_path = full
    s = ex.summarize(tmp_path, mu_file)
    assert s["b_vs"]["sb64"] == {"wins": 10, "n": 10, "mean_diff": pytest.approx(0.05), "ci_95": [pytest.approx(0.05)] * 2}
    assert s["b_vs"]["fedmgda"]["wins"] == 0 and s["b_vs"]["fedmgda"]["mean_diff"] == pytest.approx(-0.05)
    assert s["fedprox_vs_fedavg"]["wins"] == 10 and s["fedprox_vs_fedavg"]["mean_diff"] == pytest.approx(-0.05)
    assert s["forced_rounds"]["total"] == 20 and s["fedmgda_norm_ratio"] == pytest.approx(0.5)
    assert s["heads"]["published"] == ex.PUBLISHED_HEAD and s["heads"]["fedmgda"] == "new1"
    assert s["chosen_mu"] == 0.1 and s["failed_runs"] == [] and len(s["notes"]) >= 5
    assert json.loads((tmp_path / "extra" / "summary.json").read_text())["labels"] == list(ex.LABELS)


def test_summary_other_keys(full, mu_file, capsys):
    s = ex.summarize(full, mu_file)
    assert s["seeds"] == list(range(10)) and s["worst"]["vote_referee"] == [pytest.approx(0.5)] * 10
    assert s["accuracy"]["fedprox"] == [pytest.approx(0.8)] * 10
    assert s["published"]["superquantile_referee"] == [pytest.approx(0.4)] * 10
    assert s["published"]["fedavg"] == [pytest.approx(0.6)] * 10
    assert s["accuracy_gap_vs_fedavg_points"] == {l: pytest.approx(0.0) for l in ex.LABELS}
    assert s["forced_rounds"]["per_seed"] == [2] * 10 and s["forced_rounds"]["rounds"] == 300
    assert set(s["canary"]) == {"superquantile_referee_s0", "fedavg_s0", "superquantile_referee_s5", "fedavg_s5"}
    assert all(c == {"identical": True, "max_abs_diff": 0.0, "worst_measure_diff": 0.0} for c in s["canary"].values())
    assert s["heads"]["canary"] == {"s0": "new1", "s5": "new1"} and s["voided_runs"] == []
    assert s["dev_grid"] == {"chosen_mu": 0.1}
    assert len(s["provenance"]) == 40 + 4 + 20 and s["provenance"]["fedmgda_s3"]["head"] == "new1"
    assert any("oracle-gradient" in n for n in s["notes"]) and any("dev seeds" in n for n in s["notes"])
    out = capsys.readouterr().out
    assert "B lower than sb64 on 10 of 10 seeds" in out and "fedprox lower than fedavg on 10 of 10" in out


def _metrics_rows(d, loss_of):
    return "\n".join(json.dumps({"round": r, "test_loss": [loss_of(r, i) for i in range(8)], "test_acc": [0.8] * 8})
                     for r in range(31))


def test_canary_result(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir(); new.mkdir()
    base = lambda r, i: 0.5 + 0.01 * i              # device 7 is the worst one
    (old / "metrics.jsonl").write_text(_metrics_rows(old, base))
    (new / "metrics.jsonl").write_text(_metrics_rows(new, base))
    assert ex.canary_result(new, old) == {"identical": True, "max_abs_diff": 0.0, "worst_measure_diff": 0.0}
    (new / "metrics.jsonl").write_text(_metrics_rows(new, lambda r, i: base(r, i) + (0.01 if (r, i) == (30, 7) else 0)))
    got = ex.canary_result(new, old)
    assert got["identical"] is False
    assert got["max_abs_diff"] == pytest.approx(0.01)
    assert got["worst_measure_diff"] == pytest.approx(0.01 / 3)


def test_missing_run_returns_none(full, mu_file, capsys):
    import shutil
    shutil.rmtree(full / "extra" / "fedprox_s7")
    (full / "extra" / "canary_fedavg_s5" / "metrics.jsonl").write_text("")      # incomplete
    assert ex.summarize(full, mu_file) is None
    out = capsys.readouterr().out
    assert "fedprox_s7" in out and "canary_fedavg_s5" in out and "missing or incomplete" in out
    assert not (full / "extra" / "summary.json").exists()


def _edit_json(p, **kv):
    p.write_text(json.dumps({**json.loads(p.read_text()), **kv}))


def _break(out, how):
    if how == "published_head":
        _edit_json(out / "main" / "fedavg_s3" / "provenance.json", head="0123456789")
    elif how == "two_heads_in_one_arm":
        _edit_json(out / "extra" / "fedmgda_s4" / "provenance.json", head="new2")
    elif how == "dirty":
        _edit_json(out / "extra" / "sb64_s2" / "provenance.json", dirty=" M referee/mix.py")
    elif how == "data":
        _data_json(out / "extra" / "vote_referee_s6", split="other")
    elif how == "hostname":
        _edit_json(out / "extra" / "fedprox_s3" / "provenance.json", hostname="NIRMAL")   # seed 8 may move since 4 Dec
    elif how == "missing_loss":
        p = out / "extra" / "sb64_s1" / "metrics.jsonl"
        rows = [json.loads(l) for l in p.read_text().splitlines()]
        rows[12]["test_loss"][3] = None
        p.write_text("\n".join(json.dumps(r) for r in rows))


@pytest.mark.parametrize("break_it,msg", [
    ("published_head", "8fb6017"), ("two_heads_in_one_arm", "one commit"), ("dirty", "dirty"),
    ("data", "split_hashes"), ("hostname", "hostname"), ("missing_loss", "missing")])
def test_summary_refusals(full, mu_file, capsys, break_it, msg):
    _break(full, break_it)
    with pytest.raises(SystemExit) as e:
        ex.summarize(full, mu_file)
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "REFUSING" in out and msg in out
    assert not (full / "extra" / "summary.json").exists()


def test_summary_refuses_canaries_of_one_machine_on_two_commits(full, mu_file, capsys):
    _edit_json(full / "extra" / "canary_fedavg_s5" / "provenance.json", head="new2")
    with pytest.raises(SystemExit):
        ex.summarize(full, mu_file)
    assert "canar" in capsys.readouterr().out


def test_canaries_of_two_machines_may_differ(full, mu_file):
    for arm in ex.CANARY_ARMS:
        _edit_json(full / "extra" / f"canary_{arm}_s5" / "provenance.json", head="new3")
    assert ex.summarize(full, mu_file)["heads"]["canary"] == {"s0": "new1", "s5": "new3"}


def test_arms_may_be_on_different_commits(full, mu_file):
    _set_heads(full, "fedmgda", range(10), "new2")
    s = ex.summarize(full, mu_file)
    assert s["heads"]["fedmgda"] == "new2" and s["heads"]["sb64"] == "new1"


def test_non_finite_run_is_reported_as_failed_not_refused(full, mu_file, capsys):
    p = full / "extra" / "vote_referee_s3" / "metrics.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    rows[29]["test_loss"][5] = float("nan")
    p.write_text("\n".join(json.dumps(r) for r in rows))
    s = ex.summarize(full, mu_file)
    assert s["failed_runs"] == ["vote_referee_s3"]
    assert s["worst"]["vote_referee"][3] is None and s["accuracy"]["vote_referee"][3] is None
    assert s["b_vs"]["vote_referee"]["n"] == 9 and s["b_vs"]["vote_referee"]["wins"] == 9
    assert s["b_vs"]["sb64"]["n"] == 10
    assert "on 9 of 9 seeds" in capsys.readouterr().out
    text = (full / "extra" / "summary.json").read_text()
    assert "NaN" not in text and json.loads(text)["worst"]["vote_referee"][3] is None


def test_void_folders_are_listed(full, mu_file):
    (full / "extra_void" / "fedmgda_s5__aaaaaaa").mkdir(parents=True)
    assert ex.summarize(full, mu_file)["voided_runs"] == ["fedmgda_s5__aaaaaaa"]


def test_main_summarize_only(full, mu_file):
    s = ex.main(["--summarize-only", "--out-dir", str(full)], git_checks=False, mu_file=mu_file)
    assert s["labels"] == list(ex.LABELS)
    (full / "extra" / "sb64_s0" / "metrics.jsonl").write_text("")
    with pytest.raises(SystemExit) as e:
        ex.main(["--summarize-only", "--out-dir", str(full)], git_checks=False, mu_file=mu_file)
    assert e.value.code == 1


# --- Task 9 fix round 1 -----------------------------------------------------------------------

@pytest.mark.parametrize("arm", [a for a in ex.mx.ARMS if a not in ("superquantile_referee", "fedavg")])
def test_summary_refuses_any_published_arm_off_the_published_commit(full, mu_file, capsys, arm):
    _edit_json(full / "main" / f"{arm}_s4" / "provenance.json", head="0123456789")
    with pytest.raises(SystemExit) as e:
        ex.summarize(full, mu_file)
    out = capsys.readouterr().out
    assert e.value.code == 1 and "8fb6017" in out and f"main/{arm}_s4" in out


def test_summary_refuses_unused_published_run_dirty_or_without_provenance(full, mu_file, capsys):
    _edit_json(full / "main" / "uniform_s2" / "provenance.json", dirty=" M referee/mix.py")
    (full / "main" / "superquantile_s7" / "provenance.json").unlink()
    with pytest.raises(SystemExit) as e:
        ex.summarize(full, mu_file)
    out = capsys.readouterr().out
    assert e.value.code == 1 and "main/uniform_s2" in out and "dirty" in out
    assert "main/superquantile_s7: provenance.json missing" in out and "8fb6017" in out


@pytest.mark.parametrize("label", ["vote_referee", "fedmgda"])
def test_summary_refuses_missing_audit(full, mu_file, capsys, label):
    (full / "extra" / f"{label}_s6" / "audit.jsonl").unlink()
    with pytest.raises(SystemExit) as e:
        ex.summarize(full, mu_file)
    assert e.value.code == 1 and f"{label}_s6: audit.jsonl missing" in capsys.readouterr().out


def test_fedmgda_ratio_counts_rounds_and_excludes_bad_ones(full, mu_file, capsys):
    p = full / "extra" / "fedmgda_s2" / "audit.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    rows[0]["median_norm"] = 0.0
    rows[1]["update_norm"] = float("nan")
    p.write_text("\n".join(json.dumps(r) for r in rows))
    s = ex.summarize(full, mu_file)
    assert s["fedmgda_norm_ratio"] == pytest.approx(0.5)
    assert s["fedmgda_norm_ratio_rounds"] == 298 and s["fedmgda_norm_ratio_excluded"] == 2
    assert "over 298 of 300 rounds (2 excluded" in capsys.readouterr().out


def test_counts_in_every_line_and_gap_n(full, mu_file, capsys):
    p = full / "extra" / "fedmgda_s3" / "metrics.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    rows[30]["test_loss"][0] = float("inf")
    p.write_text("\n".join(json.dumps(r) for r in rows))
    s = ex.summarize(full, mu_file)
    assert s["accuracy_gap_n"] == {"sb64": 10, "vote_referee": 10, "fedmgda": 9, "fedprox": 10}
    out = capsys.readouterr().out
    acc_line = next(l for l in out.splitlines() if l.startswith("mean accuracy"))
    assert "fedmgda 80.00% (n=9)" in acc_line and "sb64 80.00% (n=10)" in acc_line
    n_line = next(l for l in out.splitlines() if l.split()[:1] == ["n"])
    assert n_line.split()[1:] == ["10", "10", "10", "10", "9", "10"]


def test_notes_use_the_spec_wording():
    assert ex.NOTES[0] == "Nothing is a claim."
    assert 'The Round 1 claim stays "not met".' in ex.NOTES
    assert "fedprox's mu was picked on dev seeds only." in ex.NOTES
    assert any("not corrected for multiple comparisons" in n for n in ex.NOTES)
    assert any("the simple version on trainer updates, not the oracle-gradient version" in n for n in ex.NOTES)
    assert any("HO-FL and the server-held validation set remain not built" in n for n in ex.NOTES)
    assert any("the monitor batch is also 64" in n for n in ex.NOTES)
    assert any("no agreement record at 64" in n for n in ex.NOTES)


def test_golden_check_refuses_clearly_without_pytest(monkeypatch):
    real_find_spec = ex.importlib.util.find_spec
    monkeypatch.setattr(ex.importlib.util, "find_spec",
                        lambda name, *a: None if name == "pytest" else real_find_spec(name, *a))
    monkeypatch.setattr(ex.subprocess, "run", lambda *a, **k: pytest.fail("must not run anything"))
    with pytest.raises(SystemExit, match="pytest is not installed"):
        ex._golden_check()


def _trace(commit, **arms):
    base = {"b": [[0.1, 0.2]], "w": [[1.0, 0.0]], "test_loss": [[0.5, float("nan")]]}
    return {"commit": commit, "arms": {a: {**base, **arms.get(a, {})} for a in ("fedavg", "referee")}}


def test_golden_differences():
    old, new = _trace(ex.PUBLISHED_HEAD), _trace("bbbbbbb5678")
    assert ex.golden_differences(old, new) == []                      # NaN compares equal to itself
    changed = _trace("bbbbbbb5678", referee={"w": [[0.9, 0.1]]})
    assert ex.golden_differences(old, changed) == ["referee: the trace differs from 8fb6017's"]
    assert any("8fb6017" in p and "recorded at" in p for p in ex.golden_differences(_trace("abc"), new))
    missing = _trace("bbbbbbb5678"); del missing["arms"]["fedavg"]
    assert ex.golden_differences(old, missing) == ["fedavg: the trace differs from 8fb6017's"]


def test_golden_check_records_both_commits_on_this_machine_and_cleans_up(monkeypatch):
    calls = []
    def run(args, cwd=None, **kw):
        args = [str(a) for a in args]
        calls.append((args, str(cwd)))
        if args[:3] == ["git", "worktree", "add"]:
            Path(args[-2]).mkdir(parents=True)
        elif "record.py" in " ".join(args):
            assert (Path(cwd) / "tests" / "golden" / "record.py").exists()
            commit = ex.PUBLISHED_HEAD if cwd != ex.ROOT else "bbbbbbb5678"
            Path(args[-1]).write_text(json.dumps(_trace(commit)))
        return ex.subprocess.CompletedProcess(args, 0)
    monkeypatch.setattr(ex.subprocess, "run", run)
    assert ex._golden_check() == []
    kinds = [a[:3] if a[0] == "git" else ["record", c == str(ex.ROOT)] for a, c in calls]
    assert kinds == [["git", "worktree", "add"], ["record", False], ["record", True],
                     ["git", "worktree", "remove"]]
    assert calls[0][0][-1] == ex.PUBLISHED_HEAD


def test_golden_check_removes_the_worktree_when_recording_fails(monkeypatch):
    calls = []
    def run(args, cwd=None, **kw):
        args = [str(a) for a in args]
        calls.append(args)
        if args[:3] == ["git", "worktree", "add"]:
            Path(args[-2]).mkdir(parents=True)
            return ex.subprocess.CompletedProcess(args, 0)
        return ex.subprocess.CompletedProcess(args, 0 if args[0] == "git" else 1)
    monkeypatch.setattr(ex.subprocess, "run", run)
    with pytest.raises(SystemExit, match="record"):
        ex._golden_check()
    assert calls[-1][:3] == ["git", "worktree", "remove"]


# --- 4 Dec amendment: seeds 5-9 may run on another host ---------------------------------------

def test_other_host_seeds_are_5_to_9():
    assert ex.OTHER_HOST_SEEDS == (5, 6, 7, 8, 9)


def test_machine_check_ignores_hostname_only_for_other_host_seeds(tmp_path):
    _published(tmp_path, [3, 5], hostname="MrRobot")
    assert ex.machine_problems(5, tmp_path, {**NOW, "hostname": "NIRMAL"}) == []
    assert any("hostname" in m for m in ex.machine_problems(3, tmp_path, {**NOW, "hostname": "NIRMAL"}))
    assert any("gpu" in m for m in ex.machine_problems(5, tmp_path, {**NOW, "hostname": "NIRMAL", "gpu": "3050"}))
    assert any("torch" in m for m in ex.machine_problems(5, tmp_path, {**NOW, "hostname": "NIRMAL", "torch": "9.9"}))


def test_nirmal_can_run_seeds_5_to_9_with_the_published_runs_copied(tmp_path, monkeypatch, mu_file):
    _published(tmp_path, [5, 6, 7, 8, 9], hostname="MrRobot")
    monkeypatch.setattr("referee.engine.run", fake_run)
    ex.run_seeds([5, 6, 7, 8, 9], tmp_path, git_checks=False, mu_file=mu_file, now={**NOW, "hostname": "NIRMAL"})
    assert len(list((tmp_path / "extra").iterdir())) == 22


def test_summary_accepts_other_host_for_seeds_5_to_9_and_reports_them(full, mu_file):
    for s in ex.OTHER_HOST_SEEDS:
        for label in ex.LABELS:
            _edit_json(full / "extra" / f"{label}_s{s}" / "provenance.json", hostname="NIRMAL")
    for arm in ex.CANARY_ARMS:
        _edit_json(full / "extra" / f"canary_{arm}_s5" / "provenance.json", hostname="NIRMAL")
    s = ex.summarize(full, mu_file)
    assert s["other_host_seeds"] == [5, 6, 7, 8, 9]


def test_summary_still_refuses_other_host_on_seeds_0_to_4(full, mu_file, capsys):
    _edit_json(full / "extra" / "fedprox_s3" / "provenance.json", hostname="NIRMAL")
    with pytest.raises(SystemExit):
        ex.summarize(full, mu_file)
    assert "hostname" in capsys.readouterr().out


def test_summary_still_refuses_other_gpu_on_seeds_5_to_9(full, mu_file, capsys):
    _edit_json(full / "extra" / "fedprox_s7" / "provenance.json", hostname="NIRMAL", gpu="3050")
    with pytest.raises(SystemExit):
        ex.summarize(full, mu_file)
    assert "gpu" in capsys.readouterr().out


def test_a_label_may_span_two_commits_with_identical_referee_code(full, mu_file, monkeypatch):
    for label in ex.LABELS:
        _set_heads(full, label, ex.OTHER_HOST_SEEDS, "new2")
    for arm in ex.CANARY_ARMS:
        _edit_json(full / "extra" / f"canary_{arm}_s5" / "provenance.json", head="new2")
    monkeypatch.setattr(ex, "_referee_tree", lambda head: "same-tree")
    s = ex.summarize(full, mu_file)
    assert s["heads"]["fedmgda"] == ["new1", "new2"] and s["heads"]["canary"] == {"s0": "new1", "s5": "new2"}


def test_a_label_on_two_commits_with_different_referee_code_is_refused(full, mu_file, monkeypatch, capsys):
    _set_heads(full, "fedmgda", [7], "new2")
    monkeypatch.setattr(ex, "_referee_tree", lambda head: {"new1": "t1", "new2": "t2"}[head])
    with pytest.raises(SystemExit):
        ex.summarize(full, mu_file)
    assert "one commit" in capsys.readouterr().out


def test_referee_tree_of_real_commits():
    # e508415 (11 Dec) still has referee/ identical to 60abd9f; HEAD may change it later
    assert ex._referee_tree("60abd9f15a3599eaaefa9117144d4de11074d36b") == ex._referee_tree("e508415")
    assert ex._referee_tree("60abd9f15a3599eaaefa9117144d4de11074d36b") != ex._referee_tree(ex.PUBLISHED_HEAD)
    assert ex._referee_tree("not-a-commit") is None
