# Cooperative inference sessions

Phase 26 added multiple active GPT-2 generations within one API process. The
bounded request queue still admits requests in FIFO order. One worker admits
up to `MEMFLOW_MAX_CONCURRENT_SESSIONS` compatible requests (default 2), then
schedules prefill and decode iterations. A later request
with a different model or runtime configuration waits until current sessions
finish. `MEMFLOW_MAX_QUEUE_CAPACITY` (default 16) applies only to waiting
requests. The two limits are independent.

```mermaid
flowchart LR
    API[FastAPI requests] --> Q[Bounded FIFO queue]
    Q --> R[Cooperative RequestManager]
    R --> S1[InferenceSession A]
    R --> S2[InferenceSession B]
    S1 --> E[Shared MemFlowEngine and GPT-2 adapter]
    S2 --> E
    E --> W[Shared weight memory manager]
    S1 --> K1[Private KV cache A]
    S2 --> K2[Private KV cache B]
    K1 --> Pool[Shared physical KV block pool]
    K2 --> Pool
    Pool --> W
```

Each `InferenceSession` owns prompt and generated tokens, position, attention
mask, sampling parameters, CPU random generator, cancellation event, timing,
and (when enabled) a separate disk-backed KV cache. Prefill computes the
prompt once; subsequent decode steps use the prior token and that session's
KV history. Without KV caching, each step recomputes full context. The
adapter's weights, eviction policy, predictive scheduler, and prefetcher are
shared. `MemFlowEngine` serializes forward passes with a lock. The legacy
`generate_ids` and `/api/inference/start` paths remain single-request paths.

Phase 27 adds padded GPT-2 batch forwards for compatible requests. The
original single-row path remains the sequential comparison mode. See
[continuous_batching.md](continuous_batching.md) for batching and metrics.

The memory manager counts resident KV blocks across attached session caches
plus resident weights and prefetch reservations against one managed budget.
It reclaims KV blocks across caches when space is needed; disk copies retain
required attention history. Admission compares each projected KV or workspace
estimate with the configured capacity and checks the sum of admitted
estimates against the shared budget. These estimates are conservative and
do not cap process RSS, model loading, activations, temporary attention
matrices, tokenizer memory, or PyTorch/MPS runtime allocations. Per-session
metrics expose logical, referenced-resident, and offloaded KV bytes. The
physical pool is counted once in managed memory; per-session referenced bytes
may overlap for shared blocks. Shared resident weight bytes must not be added
once per session.

Cancellation marks only the selected session. The worker finishes its current
prefill or decode step, then clears that session's KV blocks, deletes its
disk artifacts, and releases token tensors. Other active sessions continue.
Model weights remain loaded for later compatible requests and are released on
model/configuration change, legacy inference, or API shutdown. A process
restart loses queue state and session history. Multiple Uvicorn workers have
independent queues and model copies; this phase does not coordinate them.

Start the local API with two active slots and a 16-request waiting queue:

```bash
MEMFLOW_MAX_CONCURRENT_SESSIONS=2 MEMFLOW_MAX_QUEUE_CAPACITY=16 \
  uvicorn memflow.api.app:app --host 127.0.0.1 --port 8000
```

Submit two requests against a locally available checkpoint and inspect them:

```bash
curl -X POST http://127.0.0.1:8000/api/requests -H 'Content-Type: application/json' \
  -d '{"model_id":"gpt2","prompt":"Hello","max_new_tokens":8}'
curl -X POST http://127.0.0.1:8000/api/requests -H 'Content-Type: application/json' \
  -d '{"model_id":"gpt2","prompt":"Good morning","max_new_tokens":8}'
curl http://127.0.0.1:8000/api/requests
```

The checkpoint must be listed as available by `GET /api/models`. Request
status, per-session metrics, and cancellation are documented in [api.md](api.md).
