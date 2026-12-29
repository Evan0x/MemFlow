# MemFlow API

The optional API is a local orchestration and telemetry layer over existing
MemFlow components. It does not expose arbitrary filesystem access or shell
execution.

Install and start it on localhost:

```bash
python -m pip install -e '.[api,gpt2]'
uvicorn memflow.api.app:app --host 127.0.0.1 --port 8000
```

Endpoints:

- `GET /api/health` — service and inference status.
- `GET /api/system` — host, Python, CPU, and total-memory information.
- `GET /api/models` — supported model descriptors.
- `GET /api/config` — active configuration.
- `POST /api/config` — update configuration while idle.
- `GET /api/metrics` — timestamped memory, cache, inference, and KV metrics.
- `GET /api/memory` — memory telemetry alias.
- `GET /api/execution` — bounded execution events and scheduler timeline.
- `GET /api/benchmarks` — explicit unavailable response; benchmark files are
  not exposed through the API.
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
