# MemFlow v0.3.0 — Request queue and continuous batching

## Added

- Added `InferenceRequest`, `RequestQueue`, `RequestManager`, and lifecycle
  states for queued, admitted, prefilling, decoding, completed, cancelled,
  and failed inference work.
- Added bounded FIFO request admission with a configurable waiting capacity
  (`MEMFLOW_MAX_QUEUE_CAPACITY`, default 16).
- Added pre-admission context and request-memory estimates, request timing
  metrics, request status and cancellation endpoints, and request-scoped
  WebSocket events.
- Added a Request Queue panel to the Console Overview with active, queued,
  completed, and per-request timing information.

- Added isolated `InferenceSession` state, incremental prefill/decode, and
  round-robin scheduling for compatible requests. One shared model and memory
  manager coordinate resident weights and per-session KV blocks. The active
  session limit defaults to 2.
- Added `ContinuousBatchingEngine` with actual padded GPT-2 prefill and decode
  forwards, dynamic admission, and static and sequential comparison modes.
  Batch size, token budget, utilization, throughput, and scheduling counters
  are available through the API and Console.
- Added fixed-capacity physical KV blocks, reusable block slots, per-sequence
  block tables, reference counting, copy-on-write, and block-level offloading.
  Pool and contiguous-copy metrics are exposed through structured telemetry.

## Compatibility and limits

- Existing `/api/inference/start` and `/api/inference/stop` endpoints remain
  available. The new queue delegates every generation to `MemFlowEngine` and
  executes one forward at a time; that forward may contain several request rows.
- Active cancellation is cooperative and releases session resources when the
  current prefill or decode step returns. Queueing is process-local; multiple API workers
  do not share queue state.
- Admission estimates do not cap process RSS, activations, tokenizer memory,
  or runtime overhead and do not guarantee prevention of operating-system
  memory exhaustion.
- No benchmark or throughput improvement is claimed for queueing or batching.

## Phase 34 — Serving load benchmark and release evaluation

- Added `memflow benchmark --suite serving`, a local workload generator using
  the existing request manager, batching engine, model registry/manager, and
  global memory coordinator. It supports fixed bursts,
rate-controlled arrivals, prompt/generation sizes, repeated/unique prompts,
  concurrency 1/2/4/8/16, sequential/static/continuous modes, FIFO/adaptive,
and prefix-cache ablation.
- Exports repeat-level JSON and CSV, environment/model configuration, request
success/failure/cancellation and achieved concurrency, latency percentiles,
TTFT, inter-token latency, queue wait, process RSS, managed bytes, KV pool
utilization/fragmentation, and prefix reuse. It generates throughput/concurrency
and latency/throughput charts. The existing Benchmarks page displays its rows.
- The benchmark summary records mean, median, standard deviation, and P50/P95/P99
  statistics. Five measured repetitions are used for each feasible workload.
- Added `scripts/create_tiny_gpt2_checkpoint.py` to create a local, random-weight
  two-layer GPT-2 fixture using the already-installed GPT-2 tokenizer. This
  permits two-model routing and global quota checks without downloading weights.
- Local greedy output was checked against Transformers reference inference; the
  model-switch workload checks deterministic repeated output and routing.
The actual measured run, release metadata, reproducibility command, and
limitations are recorded in [docs/benchmark_report.md](benchmark_report.md).

### Not evaluated

The second checkpoint is a randomly initialized compatibility fixture, not a
language-quality model. Non-paged KV comparison and a v0.2.0 request-serving
comparison are unavailable because the allocator is paged-only and the
historical tag has no request manager or batching engine. No
external serving baseline was run because a comparable local setup was absent.
