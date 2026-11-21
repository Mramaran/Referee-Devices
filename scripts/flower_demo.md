# Flower demo (5 nodes) and the real CPU referee: runbook

Installed Flower: **flwr 1.44.0** (`.venv/bin/flwr --version`; pinned `flwr==1.44.0` in
`pyproject.toml`). Docs read: flower.ai/docs/framework (v1.44.x): "Run Flower with the
Deployment Engine", "Strategy" API reference, "Flower Strategy Abstraction"; plus the
installed package source listed below.

## 1. What Flower 1.44 looks like (read before changing the app)

This release has the **Message API** only; the older `NumPyClient` / `fit` / `evaluate`
/ `start_server` style is a deprecated compatibility layer and is not used here.

| Piece | Where (installed source) | What we rely on |
|---|---|---|
| `flwr.app.Message` | `flwr/app/message/message.py` | `Message(content, dst_node_id, message_type, group_id=...)` for instructions; `Message(content, reply_to=msg)` for replies. `message_id` is set by the SuperLink on push. Building one needs `TaskIdentity.run_id`/`node_id` (set by the runtime in a real ServerApp process). |
| Records | `flwr/app/message/{recorddict,arrayrecord,array,configrecord,metricrecord}.py` | `RecordDict` of `ArrayRecord` (dict of `Array`; an `Array` holds `np.save` bytes, loaded with `allow_pickle=False`, so float32/float64/int64 round-trip exactly), `ConfigRecord` (int/float/str/bytes/bool and lists), `MetricRecord` (int/float and lists). |
| `MessageType` | `flwr/app/message_type.py` | categories `train`, `evaluate`, `query`; a type may be `"<category>.<action>"`. |
| `flwr.clientapp.ClientApp` | `flwr/clientapp/client_app.py` | handlers registered with `@app.train()`, `@app.evaluate()`, `@app.query("<action>")`; `app(message, context) -> Message`. `Context.node_config` holds the SuperNode's `--node-config`, `Context.run_config` the run config, `Context.state` a `RecordDict` that persists across messages. |
| `flwr.serverapp.ServerApp` | `flwr/serverapp/server_app.py` | `app = ServerApp()`, `@app.main() def main(grid, context)`. |
| `flwr.serverapp.Grid` | `flwr/serverapp/grid/grid.py` | abstract: `set_run`, `run`, `create_message`, `get_node_ids`, `push_messages`, `pull_messages(reply_to_message_ids)`, `send_and_receive(messages, timeout=)`. Deployment uses `HttpGrid` (`flwr/superlink/grid/http_grid.py`). |
| `flwr.serverapp.strategy.Strategy` | `flwr/serverapp/strategy/strategy.py` | abstract `configure_train`, `aggregate_train`, `configure_evaluate`, `aggregate_evaluate`, `summary`; concrete `start(grid, initial_arrays, num_rounds=3, timeout=3600, train_config, evaluate_config, evaluate_fn, should_stop) -> Result`. Each round `start` does configure_train -> send_and_receive -> aggregate_train (only this may replace the global `ArrayRecord`) -> configure_evaluate -> send_and_receive -> aggregate_evaluate (returns only a `MetricRecord`) -> `evaluate_fn(round, arrays)`. |
| Simulation | `flwr/simulation` | `run_simulation` needs the Ray backend; Ray is not installed (and must not be), so tests use our own in-process `LocalGrid`. |
| Runtime | `flwr/supernode/runtime/run_clientapp.py` | the SuperNode starts **one `flwr-clientapp` process per message**; it pulls the message, the context and the FAB, runs the ClientApp once, pushes the reply and exits. Module-level caches therefore do not survive between messages. |

Deployment CLI (from `--help` of the installed binaries):

* `flower-superlink`: one HTTP server serves the Runtime, Control and Fleet APIs on
  `--host` (default `127.0.0.1`) / `--port` (default `8000`); `--insecure` disables TLS;
  runtime installation of app dependencies (`uv sync`) is **on by default**, turn it off
  with `--disable-runtime-dependency-installation`. `--fleet-api-address` and
  `--control-api-address` are deprecated.
* `flower-supernode`: `--superlink host:port` (Fleet API), `--node-config 'k1=v1 k2="str"'`
  (space-separated TOML values), `--port` (its own Runtime API for the ClientApp process,
  default 9094; unique per node on one machine), `--insecure`. Dependency installation is
  off unless `--allow-runtime-dependency-installation`.
* `flwr run [APP] [SUPERLINK] [--run-config '<k>=<v> ...'] [--stream]`: `SUPERLINK` is the
  name of a connection in the Flower config file (`flwr config list` prints its path;
  default `~/.flwr/config.toml`, or `$FLWR_HOME/config.toml`). Connections are **not** read
  from the app's pyproject in 1.44:

  ```toml
  [superlink.referee-local]
  address = "127.0.0.1:8000"
  insecure = true
  ```

* The app's `pyproject.toml` needs `[tool.flwr.app]` (`publisher`, `[tool.flwr.app.components]`
  `serverapp`/`clientapp`, optional `[tool.flwr.app.config]`); `flwr run .` builds a FAB from
  it. Ours includes only `referee/**/*.py` (`fab-include`).

## 2. How the referee round maps onto Flower

Code: `referee/flower_app/` (`client.py`, `strategy.py`, `payload.py`, `server_app.py`,
`simulation.py`). The per-round logic is the engine's own (`referee/engine.py`:
`draw_round`, `device_propose`, `device_score`, `device_loss_at`, `server_mix`), so the
Flower path and `engine.run` cannot drift apart.

| Engine step | Flower message | Who |
|---|---|---|
| (once) which node is which device | `query.hello` -> `device-idx`, `n-val`, `n-train` | every node |
| draw val/train row indices | server-side `draw_round` with `default_rng(seed)`, indices sent in messages | ServerApp |
| Propose (`train_proposal`) | `train` -> `update/delta` (float32), `num-examples` | trainers (an inference-only node replies with an empty update and `num-examples=0`) |
| median rescale | server | ServerApp |
| Score (`score_proposals`) | `evaluate` -> ScoreRow as `base-loss`, `gains`, `se` (float64) | every device |
| excess, `aggregate`, leave-one-out, audit record, new B | `aggregate_evaluate` -> `server_mix` | ServerApp |
| realised gain | `query.realised` -> validation loss at the new B | every device |
| test metrics line | server-side fp32 evaluation (measurement only, like the engine) | ServerApp |

Replies are re-ordered by device idx before anything is aggregated (Flower returns them in
arrival order). `RefereeStrategy.start` overrides the base loop because a referee round
needs a handshake, a global-B update after scoring (not after training) and a third round
trip; it still calls the four standard hooks.

Node config keys: `device-idx` (required, 0..4; 0-1 trainers, 2-4 inference-only) and
`infer-quant` (optional per-node override of the inference model: `"fp32"` on a CPU-only
machine, since `8bit` and `4bit` need CUDA in `referee/model.py`).

Outputs in `<out-dir>/<name>/`: `config.json`, `metrics.jsonl`, `audit.jsonl` (same format
as the engine) and `nodes.jsonl` (one line per round, phase and device:
`setup_seconds` = building the device in that ClientApp process, `compute_seconds` = the
step itself, `peak_rss_mb` = that process's peak resident memory).

Run config keys (`[tool.flwr.app.config]`, override with `--run-config`): every
`RunConfig` field with `-` for `_` (`local-steps` is `"20,10"` or `""`), plus `timeout`,
`wait-for-nodes`, `allow-reserved-seed`. Defaults: `name="flower-mv5"`, `seed=200`
(dev seed; 0-9 and 100-104 are refused), 30 rounds, `arm="referee"`, `infer-quant="4bit"`,
`out-dir="runs"`. Always pass an absolute `out-dir`: the ServerApp runs in a subprocess
of the SuperLink, from a different working directory.

### Already verified offline

* `pytest tests/test_flower_parity.py`: the in-process Flower run equals `engine.run` for
  all four arms (audit `w`, gains, se, excess, loo, realised to 1e-9; test loss/acc to 1e-6),
  including with shuffled reply order.
* A real deployment on one machine (SuperLink + 5 SuperNodes + `flwr run`, the exact
  flags below, ports 18000/19090-19094) with a tiny random OPT model instead of opt-125m:
  `audit.jsonl` and `metrics.jsonl` were identical (max abs diff 0.0) to `engine.run` on
  the same config. Per message, each ClientApp process spent about 6 s on setup (imports,
  data, model) and the round took about 76 s, almost all of it process start-up and
  polling: expect the real model's rounds to be dominated by this overhead too.

## 3. Before the demo (every machine)

```bash
cd <repo>
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate            # flower-superlink/-supernode/flwr-clientapp must be on PATH
# fetch the model and AG News into the Hugging Face cache once (needs internet)
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM as M; \
AutoTokenizer.from_pretrained('facebook/opt-125m'); M.from_pretrained('facebook/opt-125m'); \
from referee.data import _hf_agnews; _hf_agnews()"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1   # in every terminal from here on
flwr config list                     # shows the Flower config file path; add the connection:
```

Add to that `config.toml` (on laptop 1 only; `flwr run` is issued there):

```toml
[superlink.referee-local]
address = "127.0.0.1:8000"
insecure = true
```

Every node rebuilds the same partition from the run config (same seed, same
`max_train`), so all machines need the same code and the same cached AG News.

## 4. Step 6: 5-node demo on one machine (real model)

Six terminals on laptop 1, each with the venv activated and the offline variables set:

```bash
# A: SuperLink
flower-superlink --insecure --disable-runtime-dependency-installation
# B-F: one SuperNode per device (unique Runtime API ports)
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9094 --node-config "device-idx=0"
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9095 --node-config "device-idx=1"
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9096 --node-config "device-idx=2"
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9097 --node-config "device-idx=3"
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9098 --node-config "device-idx=4"
# G: the run (from the repo root)
flwr run . referee-local --stream --run-config "out-dir='$PWD/runs'"
python scripts/plot_curves.py runs/flower-mv5
```

No CUDA on this machine: add `infer-quant='fp32'` to `--run-config` (4-bit needs CUDA).
Expected: `curves.png` has the shape of the Task 7 `mv5` run and every device's loss falls.
With the same config as `mv5` (`seed 200`, `arm referee`, `infer-quant`), `audit.jsonl`
should equal `runs/mv5/audit.jsonl` up to GPU nondeterminism.

## 5. Step 7: the real CPU referee on a second laptop

Both laptops on one phone hotspot (or a cable). Find laptop 1's address (`ip -4 addr`,
e.g. `192.168.43.10`) and let laptop 2 reach TCP 8000 (`sudo ufw allow 8000/tcp` if a
firewall is on). Binding to `0.0.0.0` with `--insecure` exposes the unauthenticated
Control API on that network: use a private hotspot only.

Laptop 1 (server + devices 0-3):

```bash
flower-superlink --insecure --disable-runtime-dependency-installation --host 0.0.0.0
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9094 --node-config "device-idx=0"
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9095 --node-config "device-idx=1"
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9096 --node-config "device-idx=2"
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9097 --node-config "device-idx=3"
```

Laptop 2 (inference-only device 4, GPU hidden, fp32 on CPU):

```bash
CUDA_VISIBLE_DEVICES="" flower-supernode --insecure --superlink 192.168.43.10:8000 \
    --port 9094 --node-config 'device-idx=4 infer-quant="fp32"'
```

Then on laptop 1:

```bash
flwr run . referee-local --stream \
  --run-config "name='flower-referee' rounds=5 out-dir='$PWD/runs'"
```

The ServerApp waits up to `wait-for-nodes` seconds (default 600) until all five nodes are
connected, then checks that devices 0-4 each answered exactly once.

### What to record

```bash
python - <<'EOF'
import json, collections
rows = [json.loads(l) for l in open("runs/flower-referee/nodes.jsonl")]
ref = [r for r in rows if r["device"] == 4]
per_round = collections.defaultdict(float)
for r in ref:
    if r["round"] > 0:
        per_round[r["round"]] += r["setup_seconds"] + r["compute_seconds"]
print("referee busy seconds per round:", {k: round(v, 1) for k, v in per_round.items()})
print("one scoring pass (score compute_seconds):",
      [round(r["compute_seconds"], 2) for r in ref if r["phase"] == "score"])
print("referee peak RSS MB:", max(r["peak_rss_mb"] for r in ref))
print("round seconds:", [round(json.loads(l)["seconds"], 1)
      for l in open("runs/flower-referee/metrics.jsonl")][1:])
EOF
```

`compute_seconds` of the `score` phase is one scoring pass on the CPU laptop (2 proposals
on a 64-example batch). Expected: seconds, not minutes. `setup_seconds` is the per-message
cost of Flower's process-per-message ClientApp (model + data load), not of the referee
protocol. `peak_rss_mb` includes that setup.

| Quantity | Value |
|---|---|
| laptop 1 (CPU/GPU, RAM) | |
| laptop 2 (CPU, RAM) | |
| network (hotspot / cable) | |
| round seconds (metrics.jsonl, rounds 1-5) | |
| referee busy seconds per round (device 4) | |
| one scoring pass on the CPU laptop (s) | |
| referee peak memory (MB, device 4) | |
| every device's loss falls (yes/no) | |

## 6. Troubleshooting

* `only k of 5 nodes connected`: a SuperNode is down or cannot reach `--superlink`.
* `two nodes claim device i`: two SuperNodes got the same `device-idx`.
* `device i has the wrong role`: `n-trainers` in the run config does not match the indices.
* A failed ClientApp shows up as `device i failed: ...` in the `flwr run --stream` log; that
  device's row is marked absent in the audit record for that round.
* `quant='4bit' requires CUDA`: set `infer-quant="fp32"` in that node's `--node-config`
  (or in `--run-config` for all nodes).
