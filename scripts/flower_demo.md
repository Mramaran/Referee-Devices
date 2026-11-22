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
| (once) which node is which device | `query.hello` (carries b_0) -> `device-idx`, `n-val`, `n-train`, `split-hash`, `token-fp`, `quant`, `torch-device`, `monitor-loss` (the device's excess reference: its monitor-batch loss at b_0) | every node; again for any new node id before each round (rejoin) |
| draw val/train row indices | server-side `draw_round` with `default_rng(seed)`, indices sent in messages | ServerApp |
| Propose (`train_proposal`) | `train` -> `update/delta` (float32), `num-examples` | trainers (an inference-only node replies with an empty update and `num-examples=0`) |
| median rescale | server | ServerApp |
| Score (`score_proposals`) | `evaluate` -> ScoreRow as `base-loss`, `gains`, `se`, `monitor-loss` (float64) | every device |
| excess, `aggregate`, leave-one-out, audit record, new B | `aggregate_evaluate` -> `server_mix` | ServerApp |
| verify step (and, last round, realised gain) | `query.realised` -> scoring-batch loss at the new B (and, in the last round, the monitor-batch loss at the new B) | every device |
| test metrics line | server-side fp32 evaluation (measurement only, like the engine) | ServerApp |

Replies are re-ordered by device idx before anything is aggregated (Flower returns them in
arrival order). `RefereeStrategy.start` overrides the base loop because a referee round
needs a handshake, a global-B update after scoring (not after training) and a third round
trip; it still calls the four standard hooks (`evaluate_fn` / `should_stop` are rejected).

**Absent devices.** A device whose reply is an error, missing, or malformed (wrong
ScoreRow length, wrong delta shape) is absent for that round, with the reason in the
audit `note`: its proposal is left out; its ScoreRow is filled by the plan's rule (each
proposal gets the worst `c` any other present device gave, and the device keeps its last
excess, 0 if it has not reported yet), so it still counts in the worst-off quarter.
`--run-config "strict=true"` aborts the run on the first such event instead. After every
demo run check that every audit record has `present` all true (snippet in section 6).

**Node timeouts and restarts.** Every round trip waits at most `timeout` seconds
(default 600; messages carry the same TTL). A SuperNode that crashed, was stopped or whose
laptop slept is reported as unavailable as soon as the SuperLink marks it offline (its
heartbeat lapses), and its device is absent from then on (audit note
"<phase>: device i failed (The destination node is unavailable.)", phase being `train`,
`score` or `realised`). Restart it with the same command on the same machine: it
registers with a **new node id**, and before the next round the ServerApp sends it hello;
if its rows and tokens, its effective quant and its torch device (cuda/cpu) match what the
device ran with and the device's old node is offline, it takes the device back from that
round on (audit note "device i rejoined as node N"). Each new node id gets ONE hello: a
node whose hello fails, mismatches, or claims a device whose old node the SuperLink still
lists as online ("node N claims device i, which node M still serves; ignored; not asked
again") is refused for the rest of the run. So wait until the old node is gone (the
`--stream` log shows "<phase>: device i failed (The destination node is unavailable.)")
before restarting; if a restart was refused, restarting it again
gives a new node id and a new hello. Only a node that does not answer its hello within
`timeout` is asked again before the next round.

**Partition and token checks.** At `query.hello` every node reports two fingerprints:
`split-hash` (row positions and labels of its train/val/test rows, so it catches a
different run config, AG News copy or partition code) and `token-fp` (sha256 of its
tokenised val/test `input_ids`, so it catches a different tokenizer, transformers version
or prompt code). The ServerApp compares both with its own partition and tokenisation and
aborts with "device i holds different data rows" or "device i tokenises its rows
differently" (a rejoining node is refused instead).

Node config keys: `device-idx` (required, 0..4; 0-1 trainers, 2-4 inference-only) and
`infer-quant` (optional per-node override of the inference model: `"fp32"` on a CPU-only
machine, since `8bit` and `4bit` need CUDA in `referee/model.py`).

Outputs in `<out-dir>/<name>/` (all cleared when a run with the same name starts):
`config.json`, `data.json` (per-device split hashes, token fingerprints, dataset source),
`metrics.jsonl`, `audit.jsonl` (same format as the engine), `run_summary.json` (total
`wall_seconds`), `nodes.json` (per device: node id, round it joined, effective `quant` and
`torch_device`, fingerprints) and `nodes.jsonl`, one line per round, phase and device with,
for that message's ClientApp process: `device_setup_seconds` (building the Device: node
data from the disk cache plus the model), `compute_seconds` (the step itself),
`process_seconds` (wall time from the process start to the reply: Python start-up,
imports, FAB loading, device setup and the step), `peak_rss_mb` (peak resident memory of
that process), `cuda_max_allocated_mb` / `cuda_max_reserved_mb` (when the process used
CUDA; null otherwise) and, on `hello` lines, `quant` and `torch_device`.

Run config (`[tool.flwr.app.config]` in `pyproject.toml`): flwr 1.44 only accepts
`--run-config` keys that are declared there, so every `RunConfig` field is declared (with
`-` for `_`; `local-steps` is `"20,10"` or `""`) with the `RunConfig` default, plus
`timeout`, `wait-for-nodes`, `allow-reserved-seed` and `strict`. Defaults:
`name="flower-mv5"`, `seed=200` (dev seed; 0-9 and 100-104 are refused unless
`allow-reserved-seed=true`), 30 rounds, `arm="referee"`, `infer-quant="4bit"`,
`out-dir="runs"`, `timeout=600`. A relative `out-dir` resolves against the directory
`flower-superlink` was started in (the ServerApp is its subprocess; verified): start the
SuperLink from the repo root and the run lands in `<repo>/runs/<name>`. The values there
override the `RunConfig` defaults, so **after changing a `RunConfig` default (e.g. tuned
`lr`, `local_steps`, `rounds`, `score_batch` or `infer_quant`), update
`[tool.flwr.app.config]` to match and run `pytest tests/test_flower_parity.py`** (it checks
that the two agree) before Step 6. `strict` and `allow-reserved-seed` accept only
`true`/`false`.

**Per-message cost.** Flower 1.44 starts a fresh `flwr-clientapp` process for every
message, so every message pays Python start-up, imports (torch, transformers, peft,
datasets, flwr), FAB loading and the model load. Node data is not rebuilt: the first
message on a node (`query.hello`) partitions AG News by labels, tokenises only that
device's rows (val/test, plus train for a trainer; the official test split is not
touched) and saves them with `Dataset.save_to_disk` under
`$REFEREE_NODE_CACHE` (default `~/.cache/referee/nodes/<key>`), the key covering the
data-relevant config, the device idx, the tokenizer and the transformers/datasets
versions; later messages `load_from_disk`. Scoring and test evaluation only compute the
LM head at each row's prediction position (no `batch x seq x 50272` logits tensor). Five
ClientApp processes can be on one GPU at once during scoring; this was only checked with a
tiny model, so watch `nvidia-smi` during Step 6 (below) and read the `cuda_max_*_mb`
columns of `nodes.jsonl` afterwards.

### Already verified offline

* `pytest tests/test_flower_parity.py tests/test_flower_robustness.py`: the in-process
  Flower run equals `engine.run` for all four arms (audit `w`, gains, se, excess, loo,
  realised, verify, monitor loss to 1e-9; test loss/acc to 1e-6), with shuffled reply
  order too; absent devices (also in round 1), offline nodes, restarted nodes rejoining,
  malformed replies, strict mode, the partition and token checks and the node cache are
  tested.
* A real deployment on one machine (SuperLink + 5 SuperNodes + `flwr run` with the flags
  below, ports 18000/19090-19094, relative `out-dir`) with a tiny random OPT instead of
  opt-125m: `audit.jsonl` and `metrics.jsonl` identical (max abs diff 0.0) to `engine.run`
  on the same config. Timing (this machine, five SuperNodes plus the SuperLink on one
  host): every message's ClientApp process took about 22-25 s from process start to reply
  (`process_seconds`), of which about 6 s was device setup and well under 1 s the step
  itself; a round (three round trips) took 76-83 s.

### Expected duration with the real model

Per message, about 16-19 s of the tiny-model figure above is model-independent (process
start, imports, FAB loading, Flower polling); the real model adds the opt-125m load
(about 2-5 s; 4-bit on the GPU at the slow end) and the step itself (train on the GPU:
about 3-5 s for 20 steps; one scoring pass on a laptop CPU: roughly 5-15 s). So expect
about 25-40 s per round trip and 1.5-2 minutes per round (three round trips), plus the
ServerApp's test evaluation (a few seconds on a GPU, about a minute on a CPU). The first
message on each node also builds its node cache (AG News load and tokenising that
device's rows: 10-30 s), and the ServerApp tokenises the full partition once at start.

* Step 6 (30 rounds, one machine): roughly 45-60 minutes.
* Step 7 (5 rounds, two laptops): roughly 8-12 minutes, plus a minute or two of start-up.

These are estimates from the tiny-model measurement, not measurements of the real model;
record the real numbers (section 6) in `docs/midway/notes.md`.

## 3. Before the demo (every machine)

Every machine needs the same code and the same library versions (the partition and token
checks abort otherwise). Install as in the top-level `README.md` (a CPU-only laptop can use
the CPU torch build described there):

```bash
cd <repo>                                   # same git commit on both laptops
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
uv pip install --python .venv/bin/python --no-deps -e ".[dev]"
source .venv/bin/activate            # flower-superlink/-supernode/flwr-clientapp must be on PATH
# fetch the model and AG News into the Hugging Face cache once (needs internet)
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM as M; \
AutoTokenizer.from_pretrained('facebook/opt-125m'); M.from_pretrained('facebook/opt-125m'); \
from referee.data import _hf_agnews; _hf_agnews()"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1   # in every terminal from here on
flwr config list                     # shows the Flower config file path
```

Add the connection to that `config.toml` on laptop 1 (`flwr run` is issued there):

```toml
[superlink.referee-local]
address = "127.0.0.1:8000"
insecure = true
```

## 4. Step 6: 5-node demo on one machine (real model)

Seven terminals on laptop 1, each with the venv activated and the offline variables set,
all started from the repo root:

```bash
# A: SuperLink (listens on 127.0.0.1:8000 only, the default)
flower-superlink --insecure --disable-runtime-dependency-installation
# B-F: one SuperNode per device (unique Runtime API ports)
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9094 --node-config "device-idx=0"
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9095 --node-config "device-idx=1"
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9096 --node-config "device-idx=2"
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9097 --node-config "device-idx=3"
flower-supernode --insecure --superlink 127.0.0.1:8000 --port 9098 --node-config "device-idx=4"
# G: the run
flwr run . referee-local --stream
python scripts/plot_curves.py runs/flower-mv5
# H (GPU machine): GPU memory every 5 s while the run is going
nvidia-smi --query-gpu=timestamp,memory.used,memory.total --format=csv -l 5
```

No CUDA on this machine: add `--run-config "infer-quant='fp32'"` (4-bit needs CUDA).
Expected: `curves.png` has the shape of the Task 7 `mv5` run and every device's loss falls.
With the same config as `mv5` (`seed 200`, `arm referee`, same `infer-quant`),
`audit.jsonl` should equal `runs/mv5/audit.jsonl` up to GPU nondeterminism.

## 5. Step 7: the real CPU referee on a second laptop

### Security first

With `--insecure`, Flower 1.44 OSS has **no authentication** on the SuperLink's Control
and Fleet APIs, which share the one port (`--port`, default 8000). Anyone who can reach
that port can submit a run, and a run is arbitrary Python: it executes as your user on
laptop 1 (the ServerApp) and on every connected SuperNode (the ClientApp). Do not expose
the port to a network you do not control. In order of preference:

**Option 1 (recommended): SSH tunnel; the SuperLink stays on 127.0.0.1.** Laptop 1 runs
an SSH server; laptop 2 forwards its own local port 8000 to laptop 1's loopback port 8000,
and its SuperNode talks to `127.0.0.1:8000`. Installing `openssh-server` on current
Ubuntu (22.10 and later) enables `ssh.socket`, which listens on port 22 on every interface
and starts `sshd` on demand, with password login and at every boot. Harden it for the demo
and tear it down afterwards (ufw must be active with default-deny, see option 2):

```bash
# laptop 1, before the demo
sudo apt install openssh-server
sudo ufw allow from <laptop2-ip> to any port 22 proto tcp   # only laptop 2
# laptop 2: key login first (while passwords still work)
ssh-keygen -t ed25519            # if laptop 2 has no key yet
ssh-copy-id <user>@<laptop1-ip>
ssh <user>@<laptop1-ip> true     # must log in without a password prompt
# laptop 1: keys only, no root login
printf 'PasswordAuthentication no\nKbdInteractiveAuthentication no\nPermitRootLogin no\n' \
    | sudo tee /etc/ssh/sshd_config.d/01-referee-demo.conf
sudo sshd -t                     # config check; must print nothing
sudo systemctl restart ssh.service
sudo sshd -T | grep -E '^(passwordauthentication|kbdinteractiveauthentication|permitrootlogin) '
                                 # expect: no / no / no

# laptop 1, after the demo: stop and disable both the socket and the service
sudo systemctl disable --now ssh.socket ssh.service
sudo ufw delete allow from <laptop2-ip> to any port 22 proto tcp
sudo rm /etc/ssh/sshd_config.d/01-referee-demo.conf
sudo apt remove openssh-server   # if it was installed only for the demo
sudo ss -tlnp | grep ':22 '      # expect no output
```

sshd keeps the FIRST value it reads for each option, and the files in
`/etc/ssh/sshd_config.d/` are read in name order before the rest of `sshd_config`, hence
the `01-` prefix (some images ship a `50-cloud-init.conf` with `PasswordAuthentication
yes`); the `sshd -T` line confirms the result. On Ubuntu 22.04 and earlier `ssh.socket`
exists but is disabled and `ssh.service` is the listener; the same teardown command stops
and disables both.

Then:

```bash
# laptop 1: SuperLink exactly as in Step 6 (default --host 127.0.0.1, --port 8000)
flower-superlink --insecure --disable-runtime-dependency-installation
# laptop 2, terminal 1: the tunnel (keep it open for the whole demo)
ssh -N -L 8000:127.0.0.1:8000 <user>@<laptop1-ip>
# laptop 2, terminal 2: the referee SuperNode, CPU only, fp32
CUDA_VISIBLE_DEVICES="" flower-supernode --insecure --superlink 127.0.0.1:8000 \
    --port 9094 --node-config 'device-idx=4 infer-quant="fp32"'
```

Traffic is encrypted by SSH, and only someone with an SSH login on laptop 1 can reach the
SuperLink.

**Option 2: bind to the hotspot address only, firewall scoped to laptop 2.** Not
`0.0.0.0`. With `--host <laptop1-ip>` the SuperLink no longer listens on 127.0.0.1, so
laptop 1's own SuperNodes and the `flwr` connection must use that address too:

```bash
# laptop 1
sudo ufw allow from <laptop2-ip> to any port 8000 proto tcp
flower-superlink --insecure --disable-runtime-dependency-installation --host <laptop1-ip> --port 8000
flower-supernode --insecure --superlink <laptop1-ip>:8000 --port 9094 --node-config "device-idx=0"
# ... devices 1-3 likewise on ports 9095-9097
# in config.toml: [superlink.referee-local] address = "<laptop1-ip>:8000"
# laptop 2
CUDA_VISIBLE_DEVICES="" flower-supernode --insecure --superlink <laptop1-ip>:8000 \
    --port 9094 --node-config 'device-idx=4 infer-quant="fp32"'
# after the demo, on laptop 1: remove the rule
sudo ufw delete allow from <laptop2-ip> to any port 8000 proto tcp
```

The `allow` rule only protects anything if ufw is **active with default-deny for
incoming traffic**. Check first: `sudo ufw status verbose` must show `Status: active` and
`Default: deny (incoming)`. If not, run `sudo ufw default deny incoming` and
`sudo ufw enable` before the demo (and restore your previous setting afterwards).
Otherwise nothing filters the port and anyone on the hotspot can reach it; prefer
option 1.

### Network check (before starting Flower)

```bash
ip -4 addr                                     # each laptop: its hotspot address
ping -c 3 <laptop1-ip>                         # from laptop 2
nc -vz <laptop1-ip> 22                         # option 1: SSH reachable
nc -vz <laptop1-ip> 8000                       # option 2, once the SuperLink runs
```

Many phone hotspots enable **client isolation** (devices on the hotspot cannot reach each
other; ping fails although both have addresses). If so, turn it off in the hotspot
settings, use another hotspot, or connect the laptops with a cable.

### The run

First **stop laptop 1's device-4 SuperNode from Step 6** (terminal F), otherwise six
nodes connect and the run aborts with "two nodes claim device 4". Laptop 1, with the
SuperLink as in option 1 or 2 and devices 0-3 as in Step 6 (option 2:
`--superlink <laptop1-ip>:8000`), and laptop 2's SuperNode running:

```bash
flwr run . referee-local --stream --run-config "name='flower-referee' rounds=5"
```

The ServerApp waits up to `wait-for-nodes` seconds (default 600) until all five nodes are
connected, then checks that devices 0-4 each answered once with the expected rows. While
fewer than five are connected, the `flwr run --stream` log shows the ServerApp's own line
"Waiting for nodes: k/5 connected" every 2 s (none at all if all five were already up);
then the "RefereeStrategy: arm=..." summary and "[ROUND 1/5]". The run must not abort
with "two nodes claim device ..." or "only k of 5 nodes connected"; `nodes.json` afterwards shows device 4 with `torch_device: cpu` and
`quant: fp32`.

## 6. What to record

Write these numbers in `docs/midway/notes.md` (not guarded by the pilot freeze, so this
works before or after the freeze commit).

```bash
python - <<'PY'
import json, collections
run = "runs/flower-referee"
audit = [json.loads(l) for l in open(f"{run}/audit.jsonl")]
print("all devices present every round:",
      all(all(r["present"]) for r in audit if "present" in r))
print("notes:", sorted({r["note"] for r in audit if r.get("note")}))
rows = [json.loads(l) for l in open(f"{run}/nodes.jsonl")]
ref = [r for r in rows if r["device"] == 4 and r["round"] > 0]
busy = collections.defaultdict(float)
for r in ref:
    busy[r["round"]] += r["process_seconds"]
print("referee process seconds per round (score + realised):", {k: round(v, 1) for k, v in busy.items()})
print("one scoring pass (score compute_seconds):",
      [round(r["compute_seconds"], 2) for r in ref if r["phase"] == "score"])
print("referee peak RSS MB:", max(r["peak_rss_mb"] for r in ref))
print("round seconds:", [round(json.loads(l)["seconds"], 1) for l in open(f"{run}/metrics.jsonl")][1:])
PY
```

`compute_seconds` of the `score` phase is one scoring pass on the CPU laptop (2 proposals
on a 64-example batch, 3 forward passes). Expected: seconds, not minutes.
`process_seconds - compute_seconds` is Flower's per-message process overhead, not the
referee protocol. `peak_rss_mb` includes imports and the model load.

| Quantity | Value |
|---|---|
| laptop 1 (CPU/GPU, RAM) | |
| laptop 2 (CPU, RAM) | |
| network (hotspot / cable; option 1 or 2) | |
| all audit `present` flags true (yes/no) | |
| round seconds (metrics.jsonl, rounds 1-5) | |
| referee process seconds per round (device 4) | |
| one scoring pass on the CPU laptop (s) | |
| referee peak memory (MB, device 4) | |
| every device's loss falls (yes/no) | |

## 7. Troubleshooting

* `only k of 5 nodes connected`: a SuperNode is down or cannot reach `--superlink`.
* `two nodes claim device i`: two SuperNodes got the same `device-idx`.
* `device i has the wrong role`: `n-trainers` in the run config does not match the indices.
* `device i holds different data rows`: the split hash (row positions and labels)
  differs, i.e. a different run config, AG News copy or partition code on that machine;
  same commit, same run config, reinstall from `requirements.lock.txt`.
* `device i tokenises its rows differently`: the token fingerprint differs (tokenizer,
  transformers version or prompt code); reinstall from `requirements.lock.txt`, same
  commit, and delete that machine's node cache.
* A SuperNode died or its laptop slept: once the old node is gone ("device i failed (The
  destination node is unavailable.)"), restart it with the same command on the same
  machine. Its device is absent while it is down and rejoins at the next round (audit note
  "device i rejoined as node N"); the run does not wait for it beyond `timeout`. A refused
  restart ("not asked again") needs another restart, which gets a new node id.
* A failed ClientApp shows up as `<phase>: device i failed (<reason>)` (phase `train`,
  `score` or `realised`) in the `flwr run --stream` log and in the audit `note`; the device is absent for that round (or the run aborts with
  `strict=true`).
* `quant='4bit' requires CUDA`: set `infer-quant="fp32"` in that node's `--node-config`
  (or in `--run-config` for all nodes).
* Stale node cache after changing data code: delete `~/.cache/referee/nodes` (or the
  `$REFEREE_NODE_CACHE` directory).
