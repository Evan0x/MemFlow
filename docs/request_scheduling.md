# Request-level scheduling (Phase 30)

Request scheduling chooses which **inference request** to admit or serve at an
iteration boundary. It does not replace `PredictiveScheduler`, which schedules
individual weight transfers inside a model forward. The default request
policy is FIFO. A single worker still executes one GPT-2 forward at a time;
"preemption" means switching ready requests between complete forward or
sampling iterations, never interrupting a forward or discarding KV history.

## Policies

| Policy | Decision |
| --- | --- |
| `fifo` | Oldest eligible queue arrival; active requests rotate by time since last service. |
| `shortest-job` | Fewest **estimated** remaining prompt plus generation tokens. The declared maximum new tokens is an upper bound, not a known completion length. |
| `priority` | Highest caller priority (`0`–`10`), then earlier arrival. |
| `fair` | Weighted age and priority minus service already received. |
| `adaptive` | Experimental weighted age, priority, and exact-token prefix opportunity minus estimated remaining work, projected memory, and prior service. |

Every policy applies a hard age override: among **eligible** requests waiting
at least `max_wait_seconds`, the oldest goes first. This does not guarantee a
wall-clock completion bound: an incompatible model, full session capacity,
memory pressure, or a long in-progress forward can delay admission. A request
priority is an ordering hint, not an authorization or resource quota. Stored
logits are sampled before choosing another model phase, and prefill/decode
phases alternate when both are ready; policy scores order requests within the
eligible phase.

For adaptive scoring, inputs are clipped to `[0,1]`:

```text
age       = min(1, seconds_since_last_service / aging_seconds)
remaining = min(1, estimated_remaining_tokens / max_candidate_remaining_tokens)
memory    = min(1, estimated_request_bytes / current_managed_budget_bytes)
prefix    = reusable_exact_token_prefix_length / prompt_token_count
priority  = request_priority / 10
service   = min(1, completed_service_iterations / (estimated_remaining_tokens + 1))

score = c_wait*age + c_priority*priority + c_prefix*prefix
      - c_remaining*remaining - c_memory*memory - c_service*service
```

The `fair` policy uses `c_wait*age + c_priority*priority - c_service*service`.
All coefficients default to `1` and accept values from `0` to `100`.
The prefix feature uses a read-only exact-token lookup in the loaded model's
prefix index. It does not consume a prefix hit or reduce conservative KV
admission estimates. Eviction and tensor prefetch policy remain independent.

Scanning `n` candidates is `O(n)` plus prefix-index lookup for adaptive
scoring. Ordering a full candidate list is `O(n²)` with the current bounded
queue, and repeated policy decisions are held in a 512-entry ring; API
snapshots return the latest 64. Prefix lookup hashes at most the prompt's
complete blocks and verifies exact token IDs. These costs can matter for
large queues or long prompts.

## Admission and chunked prefill

`MEMFLOW_BATCH_TOKEN_BUDGET` bounds padded attention context slots per batch.
`prefill_token_budget` and `decode_token_budget` separately bound query tokens
per iteration. For GPT-2 with KV caching enabled, a long prefill is split into
chunks. Each chunk uses the existing KV block table, absolute position IDs,
and a full attention mask for its processed prefix. Intermediate logits are
discarded; only the final chunk's logits are sampled. Prefix-cache reuse can
start the first chunk after an exact compatible cached prefix. Without KV
caching, a request that exceeds the configured prefill or decode query budget
is rejected rather than truncating attention history.

Admission checks model context length, total batch context budget, rounded KV
block capacity, the configured managed budget, and the optional KV limit.
The worker only admits requests compatible with the active model and runtime
while the configured session and projected-memory limits permit them. The
memory manager still enforces physical resident allocations and in-flight
reservations. These estimates do **not** cap process RSS, activation buffers,
contiguous KV materialization, or operating-system memory pressure.

## API and metrics

`GET /api/request-scheduling` returns policy, coefficients, budgets, recent
decisions, queue latency, active-service Jain index, aggregate throughput,
and scheduling overhead. `POST /api/request-scheduling` changes these settings
while inference is idle. `POST /api/requests` accepts `priority` from `0` to
`10`. `/api/metrics` and `/ws/metrics` include structured request-scheduling
telemetry. The preemption counter counts changes in the served request set
between iterations when a previously served request is still active but yields;
`preemption_selection_seconds` measures the selection
work on those switches, not a hardware context-switch cost.

```bash
uvicorn memflow.api.app:app --host 127.0.0.1 --port 8000
curl -X POST http://127.0.0.1:8000/api/request-scheduling \
  -H 'Content-Type: application/json' \
  -d '{"policy":"adaptive","prefill_token_budget":8,"decode_token_budget":2}'
curl http://127.0.0.1:8000/api/request-scheduling
```

Startup environment variables: `MEMFLOW_REQUEST_POLICY`,
`MEMFLOW_PREFILL_TOKEN_BUDGET`, and `MEMFLOW_DECODE_TOKEN_BUDGET`. The existing
`MEMFLOW_BATCH_TOKEN_BUDGET`, `MEMFLOW_MAX_BATCH_SIZE`, and
`MEMFLOW_MAX_CONCURRENT_SESSIONS` still apply. No optimality or advantage over
FIFO is claimed without comparable measurements.
