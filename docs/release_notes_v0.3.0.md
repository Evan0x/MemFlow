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
