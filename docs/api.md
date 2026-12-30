# MemFlow API

The inference worker now uses `MemFlowEngine`. `GET /api/engine` returns its
validated configuration, execution state, shared managed memory snapshot, and
performance counters when a session is active. Values unavailable before model
initialization are `null`. `/api/config/capabilities` exposes optimization
profiles, independent scheduler lookahead, feature switches, and dynamic budget
limits. Resident weights, KV blocks, and in-flight reservations share one
managed capacity; process RSS remains a separate measurement. See
[unified_engine.md](unified_engine.md) for lifecycle and limitations.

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
npm ci
npm run dev
```

The dashboard uses `http://127.0.0.1:8000` by default. Set
`VITE_MEMFLOW_API_URL` for a different local API address.

Endpoints:

- `GET /api/health` — service and inference status.
- `GET /api/system` — host, Python, CPU, total-memory, and CPU/MPS availability information.
- `GET /api/models` — supported model descriptors.
- `GET /api/inference/session` — current or last session snapshot, generated text, bounded KV samples, events, and final metrics.
- `GET /api/config` — saved configuration for the next inference session.
- `GET /api/config/capabilities` — editable fields, choices, limits, reload requirements, and unavailable engine controls.
- `POST /api/config` — validate and save settings while no inference worker is active. Unknown settings are rejected. `kv_budget_bytes: null` restores the adapter default.
- `GET /api/metrics` — timestamped memory, cache, inference, and KV metrics.
- `GET /api/memory` — memory telemetry alias.
- `GET /api/execution` — bounded execution events and scheduler timeline; the
  latest 256 timeline entries and decisions remain available after a session
  closes, until the next session starts.
- `GET /api/benchmarks` — read-only datasets from both local `benchmark-results-after/` and `benchmark-results/` budget directories. Each directory's `results.json` is preferred; `results.csv` is a fallback, never a duplicate. The legacy `results` field still provides the preferred artifact set for older clients. No path input is accepted.
- `POST /api/inference/start` — starts one background GPT-2 session and
  returns a session ID.
- `POST /api/inference/stop` — requests cooperative cancellation.
- `WS /ws/metrics` — periodically streams telemetry and recent bounded events.

The inference start request accepts `model_id`, `prompt`, `max_new_tokens`,
`temperature`, `top_k`, `top_p`, optional `seed`, and optional per-session
`runtime` settings (`budget_bytes`, `policy`, `prefetch_depth`, `kv_cache`,
`kv_block_size`, optional `kv_budget_bytes`, `quantization`, optional `device`
set to `cpu`, `mps`, or `auto`). Defaults in the
Python adapter remain greedy. Non-default sampling parameters use CPU
multinomial sampling; a seed uses a local PyTorch generator. The API validates
the tokenized prompt plus requested output against the checkpoint context.

The API never accepts a checkpoint path from the browser. Place a complete
GPT-2 checkpoint in `models/<name>/` (or set `MEMFLOW_MODEL_DIR` before starting
the server). Each model directory needs `config.json`, `model.safetensors`, and
either `tokenizer.json` or both `vocab.json` and `merges.txt`. A complete
locally cached Hugging Face `gpt2` snapshot is also discovered. Missing
checkpoints appear as unavailable in `GET /api/models`; the API does not
download them. Generated model storage uses a temporary disk directory per
session and is cleaned up afterward.

WebSocket frames include the latest session snapshot. `token_generated`
events contain the actual token ID and decoded text delta, while the snapshot
contains the authoritative accumulated text for reconnection. Storage reads,
completed prefetch bytes, and evictions appear only when observed counters
change. The event queue and KV history are bounded. Time to first token is
measured from API worker start and includes tokenizer and model loading;
throughput is measured after the first token. Peak RSS is sampled, not a
guaranteed process maximum.

Metric values include a unit, timestamp context, availability flag, and an
optional reason when unsupported or inactive. Inference is executed in a
dedicated worker, never in the async event loop. A single active session is
allowed; stop requests are cooperative and always close the adapter's workers.
The sampling interval is configurable through `POST /api/config` using
`telemetry_interval_seconds`.

The Optimization Policies page keeps an editable draft separate from the saved
backend configuration. The GPT-2 API supports FIFO, LRU, LFU, Adaptive,
validated optimization profiles, a shared managed budget, independent
prefetch depth and scheduler lookahead, optional dynamic capacity control,
KV cache and RAM limit, and FP32/FP16/INT8 weight storage. Custom adaptive
coefficients and KV policy selection remain unavailable through this API.
Weight settings take effect after a new
model load; existing inference sessions use a snapshot. The recorded benchmark
comparison uses the small sequential benchmark model, not GPT-2 generation.

The Benchmarks page reads the API datasets and can import historical
`results.json` or `results.csv` files in the browser without uploading them.
Its JSON and CSV exports contain the selected recorded rows and provenance.
The bundled runner records CPU Linear inference, fixed budgets, FP32 defaults,
and prefetch coupled to scheduling. CPU/FP32/fixed labels are marked as
inferences from the runner code because those fields are absent from the
artifact rows. Run dates are unavailable unless explicitly recorded; artifact
modification timestamps are displayed separately. MemFlow's recorded latency
standard deviation is unavailable because the runner times all repeats as one
aggregate. Dynamic-budget, quantization accuracy, KV growth, and GPT-2 token
metrics appear only when imported or future datasets contain measurements.

The `device` configuration and runtime override select CPU (default), Apple
MPS when explicitly available, or `auto` (MPS if available, otherwise CPU).
`GET /api/config/capabilities` omits explicit MPS from device choices when
unavailable. Telemetry exposes `managed_cpu_bytes`, `managed_mps_bytes`,
`mps_available`, `mps_active`, and available PyTorch MPS allocated, driver,
and recommended-maximum counters. These overlap with process RSS on Apple
Silicon unified memory and must not be summed. See
[device_backend.md](device_backend.md).
