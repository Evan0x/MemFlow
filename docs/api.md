# MemFlow API

The optional API is a local orchestration and telemetry layer over existing
MemFlow components. It does not expose arbitrary filesystem access or shell
execution.

Install and start it on localhost:

```bash
python -m pip install -e '.[api,gpt2]'
uvicorn memflow.api.app:app --host 127.0.0.1 --port 8000
```

In another terminal, run the local dashboard:

```bash
cd frontend
npm install
npm run dev
```

The dashboard uses `http://127.0.0.1:8000` by default. Set
`VITE_MEMFLOW_API_URL` for a different local API address.

Endpoints:

- `GET /api/health` — service and inference status.
- `GET /api/system` — host, Python, CPU, and total-memory information.
- `GET /api/models` — supported model descriptors.
- `GET /api/config` — saved configuration for the next inference session.
- `GET /api/config/capabilities` — editable fields, choices, limits, reload requirements, and unavailable engine controls.
- `POST /api/config` — validate and save settings while no inference worker is active. Unknown settings are rejected. `kv_budget_bytes: null` restores the adapter default.
- `GET /api/metrics` — timestamped memory, cache, inference, and KV metrics.
- `GET /api/memory` — memory telemetry alias.
- `GET /api/execution` — bounded execution events and scheduler timeline.
- `GET /api/benchmarks` — read-only results from local `benchmark-results-after/budget-*/results.json`, falling back to `benchmark-results/`. Returns an unavailable response when artifacts are absent. No path input is accepted.
- `POST /api/inference/start` — starts one background GPT-2 session and
  returns a session ID.
- `POST /api/inference/stop` — requests cooperative cancellation.
- `WS /ws/metrics` — periodically streams telemetry and recent bounded events.

Metric values include a unit, timestamp context, availability flag, and an
optional reason when unsupported or inactive. Inference is executed in a
dedicated worker, never in the async event loop. A single active session is
allowed; stop requests are cooperative and always close the adapter's workers.
The sampling interval is configurable through `POST /api/config` using
`telemetry_interval_seconds`.

The Optimization Policies page keeps an editable draft separate from the saved
backend configuration. The GPT-2 API supports FIFO, LRU, LFU, Adaptive,
weight-cache budget, coupled prefetch depth and scheduler lookahead, optional
KV cache and RAM budget, and FP32/FP16/INT8 weight storage. Independent
lookahead, dynamic budget control, custom adaptive coefficients, and KV policy
selection are not wired into this API. These are reported as unavailable by
the capabilities endpoint. Model and weight settings take effect after a new
model load; existing inference sessions use a snapshot. The recorded benchmark
comparison uses the small sequential benchmark model, not GPT-2 generation.
