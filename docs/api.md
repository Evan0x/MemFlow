# MemFlow API

The inference worker now uses `MemFlowEngine`. `GET /api/engine` returns its
validated configuration, execution state, shared managed memory snapshot,
batching snapshot, and performance counters when a session is active. Values unavailable before model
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

## OpenAI-compatible local completions

The same FastAPI process also serves `GET /v1/models` and `POST /v1/completions`.
Only complete, locally discovered GPT-2 checkpoints appear in `/v1/models`.
The default host is localhost in the command above. The API makes no OpenAI
account or external API call. Optionally set `MEMFLOW_API_KEY` before startup;
then `/v1/*` requires `Authorization: Bearer <key>`. Keep the key private. The
MemFlow dashboard and `/api/*` endpoints remain available as before.

```bash
curl http://127.0.0.1:8000/v1/models
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local:gpt2","prompt":"Once upon a time","max_tokens":16,"temperature":0.8,"top_p":0.95,"stop":["\n"],"seed":42}'
curl -N http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local:gpt2","prompt":"Once upon a time","max_tokens":16,"stream":true,"stream_options":{"include_usage":true}}'
```

Replace `local:gpt2` with an ID returned by `/v1/models`; a cached `gpt2`
checkpoint can also appear. If `MEMFLOW_API_KEY` is set, add
`-H 'Authorization: Bearer YOUR_LOCAL_KEY'` to each curl command.

```python
import requests

base = "http://127.0.0.1:8000/v1"
headers = {"Authorization": "Bearer YOUR_LOCAL_KEY"}  # omit if no local key
model = requests.get(f"{base}/models", headers=headers).json()["data"][0]["id"]
response = requests.post(f"{base}/completions", headers=headers,
                         json={"model": model, "prompt": "Once upon a time", "max_tokens": 16})
response.raise_for_status()
print(response.json()["choices"][0]["text"])
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="YOUR_LOCAL_KEY")
# The SDK requires a key string even when MEMFLOW_API_KEY is unset; any string works then.
model = client.models.list().data[0].id
result = client.completions.create(model=model, prompt="Once upon a time", max_tokens=16)
print(result.choices[0].text)
```

Supported completion fields are `model`, a single string `prompt`,
`max_tokens` (1–4096), `temperature` (>0–5), `top_p` (>0–1), `stop` (one
string or up to four strings), `seed`, `stream`, and
`stream_options: {"include_usage": true}`. Omitted fields use local defaults.
Responses contain `id`, `object`, Unix `created` timestamp, `model`, one
choice with `finish_reason` (`length` or `stop`), and token `usage`. Streaming
uses `text/event-stream` chunks, a final finish-reason chunk, optional final
usage chunk, and `[DONE]`. Usage counts the actual tokenized prompt and sampled
tokens, including a token that completes a stop sequence. Stop text is removed
from the returned completion. Requests use the same admission queue and
continuous batching scheduler as `/api/requests`. A disconnected client
cancels its queued or active request.

`POST /v1/chat/completions` returns HTTP 400 for the current GPT-2 models:
these are plain completion models without an instruction/chat template. Supply
your own explicit text prompt to `/v1/completions` if appropriate for your
application. Multi-prompt requests, multiple choices (`n`), token ID input,
logprobs, penalties, logit bias, tools/functions, JSON response formats,
embeddings, and the rest of the OpenAI API are unsupported. Unknown request
fields are rejected with HTTP 422. Missing models return 404, a full queue
returns 429, and resource or generation failures return an error response.

For the local dashboard, prefer the repository launcher (after `npm ci`):

```bash
bash scripts/console.sh
```

The console launcher sets `VITE_MEMFLOW_API_URL` from `MEMFLOW_API_HOST` and
`MEMFLOW_API_PORT`; production builds can use a same-origin API with the value
left empty. Configure `MEMFLOW_CORS_ORIGINS` to the exact frontend origin when
serving across origins. See [security_and_deployment.md](security_and_deployment.md).

The Console's **Serving Overview** page reads the request queue, scheduler
telemetry, per-model allocations, batch counters, and physical KV block mappings
from the existing API. Copyable request examples are available on that page.
Useful local endpoints include:

```bash
curl 'http://127.0.0.1:8000/api/requests?limit=512'
curl 'http://127.0.0.1:8000/api/model-management'
curl 'http://127.0.0.1:8000/api/request-scheduling'
curl -X POST 'http://127.0.0.1:8000/api/requests' \
  -H 'Content-Type: application/json' \
  -d '{"model_id":"local:gpt2","prompt":"MemFlow is","max_new_tokens":32,"temperature":0.8,"top_p":0.95,"seed":42}'
curl -X POST 'http://127.0.0.1:8000/api/requests/REQUEST_ID/cancel'
```

`GET /api/requests?limit=N` returns up to 512 retained lifecycle records;
completed and failed request latency percentiles in the Console use those
observed samples and are marked unavailable until their sample threshold is
met. `/api/model-management` reports loaded engines and their allocated,
weight-resident, KV-resident, and reservation bytes. Its KV pool includes
bounded physical block details and sequence/layer logical-to-physical maps.
`GET /ws/metrics` carries the same bounded model snapshot with live engine
batch counters and prefix-cache measurements.

Endpoints:

- `GET /api/health` — service and inference status.
- `GET /api/system` — host, Python, CPU, total-memory, and CPU/MPS availability information.
- `GET /api/models` — supported model descriptors.
- `GET /api/model-management` — registered and loaded local models, per-instance quota and resident managed bytes, active request count, load latency, global allocations, idle age, and model eviction policy.
- `POST /api/models/{model_id}/unload` — unload all idle runtime instances for a registered model; returns HTTP 409 while that model has active requests.
- `GET /api/inference/session` — current or last session snapshot, generated text, bounded KV samples, events, and final metrics.
- `GET /api/config` — saved configuration for the next inference session.
- `GET /api/config/capabilities` — editable fields, choices, limits, reload requirements, and unavailable engine controls.
- `POST /api/config` — validate and save settings while no inference worker is active. Unknown settings are rejected. `kv_budget_bytes: null` restores the adapter default.
- `GET /api/metrics` — timestamped memory, cache, inference, and KV metrics.
- `GET /api/request-scheduling` / `POST /api/request-scheduling` — request policy,
  coefficients, prefill/decode query budgets, and bounded decisions. See
  [request_scheduling.md](request_scheduling.md).
- `POST /api/prefix-cache/clear` — release retained prefix KV entries for the loaded engine.
  `prefix_cache` telemetry reports exact-token reuse and observed first-token latency;
  see [prefix_cache.md](prefix_cache.md).
- KV telemetry includes a `kv_pool` snapshot with physical block counts,
  utilization, fragmentation, reuse, copy-on-write, and allocation overhead.
  Contiguous KV materialization and attention assembly metrics are separate
  from managed cache capacity. See [paged_kv_allocator.md](paged_kv_allocator.md).
- `GET /api/memory` — memory telemetry alias.
- `GET /api/execution` — bounded execution events and scheduler timeline; the
  latest 256 timeline entries and decisions remain available after a session
  closes, until the next session starts.
- `GET /api/benchmarks` — read-only datasets from both local `benchmark-results-after/` and `benchmark-results/` budget directories. Each directory's `results.json` is preferred; `results.csv` is a fallback, never a duplicate. The legacy `results` field still provides the preferred artifact set for older clients. No path input is accepted.
- `POST /api/inference/start` — starts one background GPT-2 session and
  returns a session ID.
- `POST /api/inference/stop` — requests cooperative cancellation.
- `POST /api/requests` — enqueue a generation request for FIFO execution and
  return its request ID and initial lifecycle record (HTTP 202).
- `GET /api/requests` — request queue counts, active sessions, pending FIFO
  order, measured batching counters, and bounded request history.
- `GET /api/requests/{request_id}` — retrieve one request lifecycle record.
- `POST /api/requests/{request_id}/cancel` — cancel a queued request
  immediately or signal cooperative cancellation to that active session.
- `WS /ws/metrics` — periodically streams telemetry and recent bounded events.

`POST /api/requests` uses the same model ID, prompt, generation parameters,
and optional runtime configuration as `/api/inference/start`. The server
tokenizes through the selected locally available checkpoint before admission;
the request record retains the actual input token IDs. Queue capacity limits
waiting requests (active sessions are separate), is configurable through
`MEMFLOW_MAX_QUEUE_CAPACITY`, and defaults to 16 locally (8 in public demo mode). A full queue returns
HTTP 429. Missing checkpoints and requests over the model context return HTTP 404
and 422 respectively. Requests whose projected KV history (when enabled) or
conservative one-layer activation workspace exceed the configured capacity
are rejected before enqueueing. Active estimates are also checked against the
shared budget before admitting another compatible session. This estimate does not model total process
RSS and does not guarantee that the operating system will avoid memory
pressure.

## Multiple local models and memory quotas

MemFlow discovers complete GPT-2 checkpoints under `models/<name>/` (or the
directory selected by `MEMFLOW_MODEL_DIR`) and a locally cached GPT-2 checkpoint.
Each registered model remains unloaded until its first admitted request. Every
runtime configuration gets an isolated `MemFlowEngine`, tensor store, weight
records, KV block pool, and prefix cache. The request scheduler can interleave
and batch requests only within the same engine; different model architectures
and checkpoints never share weights or KV blocks. GPT-2 is the only supported
architecture in this phase.

`MEMFLOW_GLOBAL_MEMORY_BYTES` sets the process-wide managed cache quota. It
defaults to the existing single-engine `budget_bytes` configuration
(256 MiB). `MEMFLOW_MODEL_QUOTAS` optionally sets per-model upper limits as a
JSON object keyed by model ID, for example
`{"local:small":134217728,"local:large":268435456}`. The coordinator
redistributes the global allowance across loaded model runtime instances using
active request counts as demand. Each model's existing memory manager still
accounts for resident weights, resident KV blocks, and prefetch reservations
inside its assigned quota. Temporary compute allocations and total process RSS
are not hard capped by this logical managed-memory budget.

`MEMFLOW_MODEL_IDLE_SECONDS` controls idle unloading (default 300; zero unloads
as soon as an instance becomes idle). `MEMFLOW_MODEL_EVICTION_POLICY` accepts
`lru` (default) or `lfu`. An active request holds a model lease, so manual and
idle eviction skip that instance until the request closes. If quotas cannot be
redistributed safely under current pinned/reserved allocations, new model
admission fails with a resource error. The implementation does not load all
registered checkpoints at startup and does not provide cross-process sharing.

Request states are `Queued`, `Admitted`, `Prefilling`, `Decoding`,
`Completed`, `Cancelled`, and `Failed`. State transitions and output updates
are included in `/ws/metrics` as `request_*` events with `request_id` and a
request snapshot. Per-request timing fields are queue waiting, execution,
time to first token, and end-to-end duration. Execution starts at the
`Prefilling` transition; waiting includes first-use model setup. Time to
first token uses the prefill start boundary, while end-to-end latency starts
when request submission begins and includes tokenization, queueing, and model
setup. The request list omits generated text to keep polling responses bounded; the individual
status endpoint includes it. The request history is bounded to the most
recent 512 records. Cancellation is cooperative: active resources
are released after the current prefill or decode step returns; a queued request is
removed without model initialization.

`GET /api/requests` returns `active_sessions` and `max_concurrent_sessions`.
`session_metrics` reports token position, throughput after the first token,
per-session KV logical/resident/offloaded bytes, and shared weight-cache bytes.
Shared weight bytes must not be summed across sessions. `/api/metrics` and
`/ws/metrics` expose active `request_sessions` and an active-session count.
`request_session_updated` events carry observed metrics after each step.
Set `MEMFLOW_MAX_CONCURRENT_SESSIONS` before startup (default: 2).

`MEMFLOW_BATCH_MODE` selects `continuous` (default), `static`, or
`sequential`. `MEMFLOW_MAX_BATCH_SIZE` defaults to 2, and
`MEMFLOW_BATCH_TOKEN_BUDGET` defaults to 2048 padded context slots.
`GET /api/requests` reports batch iterations and actual batched forwards;
`/api/metrics` and `/ws/metrics` expose utilization, aggregate throughput,
and scheduling overhead. `batch_iteration` events include phase, request IDs,
row count, and duration. See [continuous_batching.md](continuous_batching.md).

The existing `/api/inference/start` and `/api/inference/stop` endpoints remain
supported and retain their single-session response contract. The queue
batches compatible sessions on one worker. Whole forward passes are
serialized, and legacy inference is rejected while queue work is pending. This is not a
multi-process or multi-worker serving system. See [concurrency.md](concurrency.md).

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

Example queue submission and status lookup:

```bash
curl -sS http://127.0.0.1:8000/api/requests \
  -H 'Content-Type: application/json' \
  -d '{"model_id":"gpt2","prompt":"MemFlow is","max_new_tokens":8}'
curl -sS http://127.0.0.1:8000/api/requests/REQUEST_ID
```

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
dedicated worker, never in the async event loop. The legacy endpoint allows
one active session; the request API adds bounded FIFO waiting and cooperative
session interleaving. Stop requests are cooperative and close
the adapter's workers.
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
