# MemFlow Console

## Install and start

From the repository root, with Python 3.9+ and a current Node.js/npm install:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[api,gpt2]'
cd frontend && npm ci && cd ..
bash scripts/console.sh
```

Open `http://127.0.0.1:5173`. The launcher starts the API at
`http://127.0.0.1:8000` and the Vite frontend on localhost. Use
`MEMFLOW_API_PORT=8001 MEMFLOW_FRONTEND_PORT=5174 bash scripts/console.sh` to
change both ports. Press Ctrl+C to stop them. For a production frontend bundle,
run `cd frontend && npm run build`; the output is `frontend/dist/`. This does
not start the API or serve the bundle. The Python CLI remains available with
`.venv/bin/memflow --help`.

## Architecture and telemetry

```mermaid
flowchart LR
    UI[React pages] --> State[Zustand runtime store]
    State --> REST[FastAPI REST endpoints]
    State --> WS[Metrics WebSocket]
    REST --> Worker[Existing GPT-2 adapter in worker thread]
    WS --> Worker
    Worker --> Manager[Memory manager / scheduler / KV cache]
    Manager --> Storage[(Local safetensors)]
    REST --> Artifacts[(Recorded benchmark files)]
```

`frontend/src/lib/api.ts` centralizes API URLs and requests. The layout owns
the WebSocket and cleans it up on unmount; it reconnects with bounded
exponential backoff. The store receives telemetry and session snapshots,
keeps up to 120 chart samples at most once per second, and restores the
authoritative session text after reconnecting. While the WebSocket is down,
REST polling refreshes metrics and session state. Health and execution state
are polled every two seconds; configuration and model lists refresh every 30
seconds and on reconnection. Polling pauses when the tab is hidden. Route-level
code splitting keeps heavier graph and benchmark components out of the first
page load.

The API streams actual timestamped measurements. Its event queue, KV history,
and retained scheduler timeline are bounded. A missing or inactive metric is
shown as **Unavailable**, not zero. Process RSS includes Python, PyTorch,
activations, and other process allocations. Managed cache is the engine's
logical resident model-weight count; it is not additive with RSS. KV logical,
resident, and offloaded bytes are separate; the managed weight budget does
not include KV state, activations, or runtime overhead. In-flight reservations
are capacity bookkeeping and are not another resident allocation to add to
RSS. Peak RSS is sampled and can miss a short-lived maximum. Storage byte
counters report logical reads, which may be served by the operating-system
cache. The execution graph is planned structure; scheduler timeline entries
and emitted events are observations where available. GPT-2 block timing is
not measured per block in the current adapter, so the console shows it as
unavailable.

For endpoint payloads and configuration constraints, see [api.md](api.md).

## Demonstration walkthrough

1. Place a complete local GPT-2 checkpoint in `models/<name>/` with
   `config.json`, `model.safetensors`, and tokenizer files, or use a complete
   locally cached Hugging Face `gpt2` snapshot. Open **Inference Playground**
   and select the available model.
2. Enter a prompt and generation settings. Choose supported weight budget,
   eviction policy, prefetch depth, KV cache, and precision. Select **Start
   Generation**. Generated text and session status come from the actual worker.
   Use **Stop Generation** to request cooperative cancellation.
3. Open **Overview** and **Memory** to watch RSS, managed weight cache, budget,
   KV growth, reservations, tensor residency, and backend events. Values that
   are unavailable between sessions are labeled as such.
4. Open **Execution Graph** to inspect the planned GPT-2 operation graph,
   tensor lifetimes, recent events, and any recorded scheduler decisions.
   Export the execution plan or timeline as JSON if needed.
5. Open **Optimization Policies**. Edit the draft, review backend constraints,
   and apply it while inference is idle. Supported settings take effect for
   the next session. Unsupported adaptive coefficients and KV replacement
   policy remain marked unavailable by the backend.
6. Open **Benchmarks** to filter recorded local runs and select comparable
   model, workload, precision, and hardware conditions. Inspect the warning
   panel before comparing runs; export selected rows as CSV or JSON. Importing
   a historical result file stays in the browser and does not run benchmarks.

## Capture actual screenshots and video

Start both services, run a real local inference or load real benchmark
artifacts, and wait for visible measured data. On macOS, press Shift–Command–4
to capture a selected dashboard region or Shift–Command–5 to capture the
window or record a screen video. QuickTime Player can also make a screen
recording. Visit each page in the walkthrough and capture the browser with
the timestamp, units, and availability labels visible. Keep raw captures in
`captures/` (ignored by Git) and review them before publication; prompts and
local file names may be visible. Do not relabel unavailable metrics or insert
simulated values. No screenshots or video are bundled with this repository.

## Current limitations

The console is a local development UI. GPT-2 is the supported Transformer
adapter, CPU is the default execution device, Apple MPS is optional, and generation requires local
weights. A benchmark chart only reflects artifact files that are present;
the console does not start benchmark jobs. Profiles, dynamic managed capacity,
and independent scheduling lookahead are available. Custom adaptive
coefficients and KV policy selection remain unavailable. Browser telemetry history is
bounded and resets on page reload; the backend keeps only the latest session
and bounded events. The API binds to localhost in the launcher and has no
authentication; do not expose it on a public interface.
