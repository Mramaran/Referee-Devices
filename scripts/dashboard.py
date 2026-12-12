"""Live demo dashboard: ``python scripts/dashboard.py`` then open http://127.0.0.1:8765.

Reads run folders under ``runs/`` (``config.json``, ``metrics.jsonl``, ``audit.jsonl``) and
shows, per round, every device's test loss and accuracy, the referee score table and the
mixing weights. While ``scripts/run.py`` is writing a run, the page follows it round by
round; a finished run can be replayed. Read-only: it never writes into ``runs/``.
Standard library only, and the page loads nothing from the internet.
"""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_name("dashboard.html")
FIGURES_DIR = ROOT / "docs" / "midway" / "figures"
MAX_LINES = 10_000  # bound on rows read from one jsonl file
# committed 10-seed results behind the Evidence view (the same files the pitch deck reads)
SUMMARY_FILES: dict[str, Path] = {
    "main": ROOT / "docs" / "midway" / "main_summary.json",
    "extra": ROOT / "docs" / "midway" / "extra_summary.json",
    "deck": ROOT / "docs" / "pitch" / "deck_numbers.json",
}


def _finite(x):
    """JSON-safe number: non-finite and non-numeric values become None."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x) if math.isfinite(x) else None


def _vec(v) -> list:
    return [_finite(x) for x in v] if isinstance(v, list) else []


def _mat(m) -> list:
    return [_vec(r) for r in m] if isinstance(m, list) else []


def read_jsonl(path: Path) -> list[dict]:
    """Complete JSON rows of a file another process may be appending to.

    A line that does not parse (typically the last one, half-written) is skipped."""
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= MAX_LINES:
                break
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and isinstance(row.get("round"), int):
                rows.append(row)
    return rows


def worst(values: list) -> tuple[int | None, float | None]:
    """(index, value) of the largest finite value, or (None, None)."""
    best = (None, None)
    for i, v in enumerate(values):
        if v is not None and (best[1] is None or v > best[1]):
            best = (i, v)
    return best


def _mean(values: list) -> float | None:
    xs = [v for v in values if v is not None]
    return sum(xs) / len(xs) if xs else None


def load_state(run_dir: Path) -> dict:
    """Everything the page shows for one run, built only from the run's own files."""
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"{run_dir}: no config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    n_trainers = int(cfg.get("n_trainers", 0))
    n_devices = n_trainers + int(cfg.get("n_infer_only", 0))

    metrics = {r["round"]: r for r in read_jsonl(run_dir / "metrics.jsonl")}
    # A round's audit record is spread over several lines (the mix, then set_fields lines such
    # as "verify" and "realised"); merge them in order, as referee.audit.read_audit does.
    audits: dict[int, dict] = {}
    for r in read_jsonl(run_dir / "audit.jsonl"):
        audits.setdefault(r["round"], {}).update(r)

    rounds = []
    for rnd in sorted(metrics):
        m = metrics[rnd]
        loss, acc = _vec(m.get("test_loss")), _vec(m.get("test_acc"))
        wi, wv = worst(loss)
        entry = {
            "round": rnd, "test_loss": loss, "test_acc": acc,
            "worst_device": wi, "worst_loss": wv, "mean_acc": _mean(acc),
            "min_acc": min((a for a in acc if a is not None), default=None),
            "seconds": _finite(m.get("seconds")),
        }
        a = audits.get(rnd)
        if a is not None and "w" in a:
            entry["mix"] = {
                "w": _vec(a.get("w")),
                "owner": [o for o in a.get("owner", list(range(len(a.get("w", [])))))
                          if isinstance(o, int)],
                "gains": _mat(a.get("gains")),
                "se": _mat(a.get("se")),
                "predicted": _vec(a.get("predicted")),
                "present": [bool(p) for p in a.get("present", [])],
                "used_rows": [int(u) for u in a.get("used_rows", []) if isinstance(u, int)],
                "no_update": bool(a.get("no_update", False)),
                "note": str(a.get("note", ""))[:500],
            }
        rounds.append(entry)

    total = cfg.get("rounds")
    finished = (run_dir / "run_summary.json").exists()
    return {
        "name": cfg.get("name", run_dir.name),
        "config": {k: cfg.get(k) for k in (
            "arm", "seed", "n_trainers", "n_infer_only", "rounds", "infer_quant",
            "score_batch", "lr", "tail_frac", "lam", "big_share", "drop")},
        "n_devices": n_devices,
        "roles": ["trainer" if i < n_trainers else "referee" for i in range(n_devices)],
        "rounds": rounds,
        "rounds_done": rounds[-1]["round"] if rounds else None,
        "rounds_total": total,
        "status": "finished" if finished else ("running" if rounds else "starting"),
    }


def load_summary() -> dict:
    """The committed summaries the Evidence view draws; a missing file is FileNotFoundError."""
    loaded = {}
    for key, path in SUMMARY_FILES.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}")
        loaded[key] = json.loads(path.read_text(encoding="utf-8"))
    return {"main": loaded["main"], "extra": loaded["extra"],
            "share": loaded["deck"].get("big_device_share", {})}


def list_runs(runs_dir: Path, limit: int = 500) -> list[dict]:
    """Run folders (anything with a config.json) under ``runs_dir``, newest first."""
    found = []
    if runs_dir.is_dir():
        for cfg in runs_dir.glob("**/config.json"):
            if len(found) >= limit:
                break
            d = cfg.parent
            stamp = max((p.stat().st_mtime for p in (cfg, d / "metrics.jsonl") if p.exists()),
                        default=0.0)
            found.append({"name": d.relative_to(runs_dir).as_posix(), "mtime": stamp})
    found.sort(key=lambda r: r["mtime"], reverse=True)
    return found


def resolve_run(runs_dir: Path, name: str) -> Path:
    """The run folder ``name`` inside ``runs_dir``; refuses anything that leaves it."""
    base = runs_dir.resolve()
    d = (base / name).resolve()
    if not name or d == base or not d.is_relative_to(base):
        raise ValueError(f"not a run under {base}: {name!r}")
    if not (d / "config.json").exists():
        raise FileNotFoundError(f"no run named {name!r}")
    return d


def resolve_figure(name: str) -> Path:
    """A committed result figure by file name (no paths)."""
    if "/" in name or "\\" in name or not name.endswith(".png"):
        raise ValueError(f"not a figure name: {name!r}")
    p = FIGURES_DIR / name
    if not p.is_file():
        raise FileNotFoundError(name)
    return p


def make_handler(runs_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the terminal quiet during a demo
            pass

        def _send(self, status, body: bytes, ctype: str):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status=HTTPStatus.OK):
            self._send(status, json.dumps(obj, allow_nan=False).encode(), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            try:
                if url.path in ("/", "/index.html"):
                    self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/runs":
                    self._json({"runs": list_runs(runs_dir),
                                "figures": sorted(p.name for p in FIGURES_DIR.glob("*.png"))})
                elif url.path == "/api/state":
                    self._json(load_state(resolve_run(runs_dir, q.get("run", [""])[0])))
                elif url.path == "/api/summary":
                    self._json(load_summary())
                elif url.path.startswith("/figures/"):
                    p = resolve_figure(url.path.removeprefix("/figures/"))
                    self._send(HTTPStatus.OK, p.read_bytes(),
                               mimetypes.guess_type(p.name)[0] or "image/png")
                else:
                    self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except (ValueError, FileNotFoundError) as e:
                self._json({"error": str(e)}, HTTPStatus.NOT_FOUND)
            except (json.JSONDecodeError, OSError) as e:
                self._json({"error": f"could not read run: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs-dir", default=str(ROOT / "runs"), help="default: <repo>/runs")
    p.add_argument("--host", default="127.0.0.1",
                   help="default 127.0.0.1 (this machine only); 0.0.0.0 shares it on the network")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args(argv)
    runs_dir = Path(args.runs_dir).resolve()
    if not runs_dir.is_dir():
        sys.exit(f"no runs folder at {runs_dir}; start a run first (docs/SETUP.md, section 6)")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runs_dir))
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    print(f"dashboard: http://{shown}:{args.port}   (runs from {runs_dir}; Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
