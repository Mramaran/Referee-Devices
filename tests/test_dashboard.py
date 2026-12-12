import importlib.util
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_dashboard", ROOT / "scripts" / "dashboard.py")
db = importlib.util.module_from_spec(spec)
spec.loader.exec_module(db)


def _run(base: Path, name="r", rounds=2, finished=False, partial_tail=False):
    d = base / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(
        {"name": name, "arm": "superquantile_referee", "seed": 200, "n_trainers": 2,
         "n_infer_only": 2, "rounds": rounds, "infer_quant": "4bit", "big_share": 0.6}))
    lines = [json.dumps({"round": r, "seconds": 1.0,
                         "test_loss": [1.0 - 0.1 * r, 0.5, 2.0 - 0.5 * r, 0.7],
                         "test_acc": [0.5 + 0.1 * r, 0.8, 0.4, 0.7]}) for r in range(rounds + 1)]
    if partial_tail:
        lines.append('{"round": 9, "test_lo')
    (d / "metrics.jsonl").write_text("\n".join(lines))
    # as referee.audit writes it: the mix line, then follow-up lines for the same round
    audit = []
    for r in range(1, rounds + 1):
        audit += [{"round": r, "w": [0.6, 0.4], "owner": [0, 1], "no_update": False, "note": "",
                   "gains": [[0.0, 0.1], [-0.2, 0.0], [0.3, -1000.0], [0.05, 0.02]],
                   "se": [[0, 0.01]] * 4, "predicted": [0.1] * 4, "present": [True] * 4,
                   "used_rows": [0, 1, 2, 3]},
                  {"round": r, "verify": [0.1] * 4}, {"round": r, "realised": [0.1] * 4}]
    (d / "audit.jsonl").write_text("\n".join(json.dumps(x) for x in audit))
    if finished:
        (d / "run_summary.json").write_text("{}")
    return d


def test_load_state_rounds_mix_and_worst(tmp_path):
    st = db.load_state(_run(tmp_path, finished=True))
    assert st["status"] == "finished" and st["rounds_total"] == 2 and st["rounds_done"] == 2
    assert st["roles"] == ["trainer", "trainer", "referee", "referee"]
    assert st["config"]["big_share"] == 0.6  # shown on the big-data site's card
    r0, r1 = st["rounds"][0], st["rounds"][1]
    assert "mix" not in r0  # round 0 is the starting model, nothing mixed
    assert r0["worst_device"] == 2 and r0["worst_loss"] == 2.0
    assert r1["worst_device"] == 2 and r1["worst_loss"] == pytest.approx(1.5)
    assert r1["mix"]["w"] == [0.6, 0.4] and r1["mix"]["owner"] == [0, 1]
    assert r1["mix"]["gains"][2] == [0.3, -1000.0]
    assert r1["mean_acc"] == pytest.approx((0.6 + 0.8 + 0.4 + 0.7) / 4)
    assert r1["min_acc"] == 0.4


def test_running_run_skips_half_written_line(tmp_path):
    st = db.load_state(_run(tmp_path, partial_tail=True))
    assert st["status"] == "running"
    assert [r["round"] for r in st["rounds"]] == [0, 1, 2]


def test_starting_run_has_no_rounds(tmp_path):
    d = _run(tmp_path)
    (d / "metrics.jsonl").unlink()
    st = db.load_state(d)
    assert st["status"] == "starting" and st["rounds"] == [] and st["rounds_done"] is None


def test_non_finite_values_become_none(tmp_path):
    d = _run(tmp_path, rounds=0)
    (d / "metrics.jsonl").write_text(json.dumps(
        {"round": 0, "test_loss": [float("nan"), 1.0, None, "x"], "test_acc": [0.1, 0.2, 0.3, 0.4]}))
    r0 = db.load_state(d)["rounds"][0]
    assert r0["test_loss"] == [None, 1.0, None, None]
    assert r0["worst_device"] == 1
    json.dumps(r0, allow_nan=False)


def test_resolve_run_refuses_paths_outside(tmp_path):
    runs = tmp_path / "runs"
    _run(runs, name="main/b_s0")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "config.json").write_text("{}")
    assert db.resolve_run(runs, "main/b_s0") == (runs / "main" / "b_s0").resolve()
    for bad in ("../outside", "", ".", "/etc"):
        with pytest.raises(ValueError):
            db.resolve_run(runs, bad)
    with pytest.raises(FileNotFoundError):
        db.resolve_run(runs, "main")


def test_resolve_figure_takes_names_only():
    for bad in ("../x.png", "a/b.png", "notes.md"):
        with pytest.raises(ValueError):
            db.resolve_figure(bad)


def test_list_runs_newest_first(tmp_path):
    import os
    a, b = _run(tmp_path, name="a"), _run(tmp_path, name="sub/b")
    for p in (a / "config.json", a / "metrics.jsonl"):
        os.utime(p, (1, 1))
    assert [r["name"] for r in db.list_runs(tmp_path)] == ["sub/b", "a"]


def test_server_endpoints(tmp_path):
    _run(tmp_path, name="demo", finished=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), db.make_handler(tmp_path))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "Referee Devices" in page
        runs = json.loads(urllib.request.urlopen(base + "/api/runs").read())
        assert [r["name"] for r in runs["runs"]] == ["demo"]
        st = json.loads(urllib.request.urlopen(base + "/api/state?run=demo").read())
        assert st["status"] == "finished"
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/api/state?run=../../etc")
        assert e.value.code == 404
    finally:
        srv.shutdown()
        srv.server_close()


def _serve(runs_dir):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), db.make_handler(runs_dir))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _get(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_summary_endpoint_serves_committed_files(tmp_path):
    srv, base = _serve(tmp_path)
    try:
        status, body = _get(base + "/api/summary")
    finally:
        srv.shutdown()
        srv.server_close()
    assert status == 200
    assert body["main"]["wins"]["superquantile"] == 7
    assert round(body["share"]["superquantile_referee"], 3) == 0.823
    assert "b_vs" in body["extra"]


def test_summary_endpoint_missing_file_is_404(tmp_path, monkeypatch):
    monkeypatch.setitem(db.SUMMARY_FILES, "main", tmp_path / "nope.json")
    srv, base = _serve(tmp_path)
    try:
        status, body = _get(base + "/api/summary")
    finally:
        srv.shutdown()
        srv.server_close()
    assert status == 404 and "missing" in body["error"]


def test_load_state_keeps_absent_device(tmp_path):
    d = _run(tmp_path, rounds=3)
    lines = [json.loads(x) for x in (d / "audit.jsonl").read_text().splitlines()]
    for x in lines:
        if x["round"] == 2 and "w" in x:
            x.update(present=[True, False, True, True], owner=[0], w=[1.0])
    (d / "audit.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    mix = db.load_state(d)["rounds"][2]["mix"]
    assert mix["present"] == [True, False, True, True] and mix["owner"] == [0] and mix["w"] == [1.0]


def test_state_config_carries_drop(tmp_path):
    d = _run(tmp_path)
    cfg = json.loads((d / "config.json").read_text())
    (d / "config.json").write_text(json.dumps({**cfg, "drop": "2:2"}))
    assert db.load_state(d)["config"]["drop"] == "2:2"
