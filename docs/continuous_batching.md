# Continuous batching for GPT-2

`ContinuousBatchingEngine` schedules active request sessions at iteration
boundaries. It admits compatible queued requests between iterations, up to the
active-session limit. Prefill and decode use separate cohorts. A prefill
cohort contains new prompts; a decode cohort contains one query per session
when KV caching is enabled. The first token can be sampled from stored
prefill logits without another model forward. Completed and cancelled
sessions leave the active set, and their KV blocks are deleted.

## Actual batched forward

`GPT2Adapter.forward_batch` performs one PyTorch forward over a batch tensor.
For prefill, prompts are padded on the right. An attention mask prevents
padded keys from contributing to attention, and each row has its own position
IDs. The adapter stores only real tokens in that row's KV cache. During
decode, it gathers each row's prior KV history, pads histories to the longest
row, masks padded keys, and uses the true next position for that row. The
final language-model projection returns only the final real token's logits
per row, avoiding a padded sequence of vocabulary logits. Each row is sampled
with its own parameters and CPU random generator. Masked input tokens supplied
to `InferenceSession` are compacted before prefill so they do not become KV
history or shift position IDs.

Each row's KV history is resolved through its logical-to-physical block table.
The adapter still assembles contiguous K/V tensors before PyTorch attention;
pool residency and temporary assembly are reported separately. See
[paged_kv_allocator.md](paged_kv_allocator.md).

The request-level scheduler can split GPT-2 prefill into bounded query-token
chunks when KV caching is enabled. Each chunk appends to the same ordered KV
table and uses absolute positions. Separate prefill and decode query budgets
are described in [request_scheduling.md](request_scheduling.md).

The adapter's model weights, eviction policy, and memory manager are shared.
The forward pass is batched, but there is one worker and one model forward at
a time. The model is not computed in parallel across independent workers.
The block-based KV cache remains per session and may store blocks on disk;
this is not a PagedAttention kernel.

## Scheduling and capacity

Set these environment variables before starting the API:

| Variable | Default | Meaning |
| --- | ---: | --- |
| `MEMFLOW_BATCH_MODE` | `continuous` | `continuous`, `static`, or `sequential` |
| `MEMFLOW_MAX_BATCH_SIZE` | `2` | Maximum rows in one model forward |
| `MEMFLOW_BATCH_TOKEN_BUDGET` | `2048` | Maximum padded context slots per batch |
| `MEMFLOW_MAX_CONCURRENT_SESSIONS` | `2` | Maximum admitted request sessions |
| `MEMFLOW_MAX_QUEUE_CAPACITY` | `16` | Maximum waiting requests |

The scheduler selects the earliest compatible sessions in FIFO order within
each phase. It alternates prefill and decode when both are waiting, so an
incoming prompt stream does not indefinitely starve decoding. It
limits a batch by maximum rows, padded context slots (`rows × longest
context`), the shared managed budget after prefetch reservations, and an
estimated attention-score allocation relative to currently available system
memory. Individual requests whose maximum context exceeds the token budget
are rejected at submission. Runtime configurations and model IDs must match
to share a loaded model. These checks are planning estimates; total process
RSS and temporary PyTorch allocations are not capped by the managed budget.

`continuous` admits new requests between iterations. `static` fills an
initial cohort and waits for it to finish before admitting another cohort.
`sequential` admits one request at a time and uses the original single-row
forward path. These modes are comparison baselines, not benchmark claims.

## Metrics and limits

`GET /api/requests` includes `batching` counters. `/api/metrics` and the
WebSocket publish query utilization, context utilization, aggregate
throughput, scheduling overhead, actual batched-forward count, and peak batch
size. `batch_iteration` events include phase, row count, duration, and request
IDs. A batched-forward count increments only when one forward has more than
one row. Query utilization is real query positions divided by padded query
positions; context utilization uses KV-context positions. Aggregate
throughput divides generated tokens by measured active iteration time plus
scheduling overhead; it excludes idle queue time and model loading. Request
records retain their own waiting, first-token, execution, and end-to-end
latencies. No performance advantage is claimed without comparable measured
runs.

Only the GPT-2 adapter supports this batch path. Requests are batch size one
individually; continuous batching combines them. CPU is the default device.
On MPS, unsupported PyTorch operations fail with the existing explicit CPU
restart message; MPS batching has not been benchmarked here. Very uneven
sequence lengths waste padded context and may favor smaller batches. KV-cache
disk retrieval can dominate decode time. Multiple Uvicorn workers have
independent queues and model copies.

## Local execution

```bash
python3 -m pip install -e '.[api,gpt2]'
MEMFLOW_BATCH_MODE=continuous MEMFLOW_MAX_BATCH_SIZE=2 \
MEMFLOW_BATCH_TOKEN_BUDGET=2048 MEMFLOW_MAX_CONCURRENT_SESSIONS=2 \
uvicorn memflow.api.app:app --host 127.0.0.1 --port 8000
```

Use `POST /api/requests` for multiple locally available GPT-2 requests and
inspect `GET /api/requests`. Restart with `MEMFLOW_BATCH_MODE=static` or
`MEMFLOW_BATCH_MODE=sequential` to compare modes under the same model, prompts,
precision, and budget. See [api.md](api.md) for request fields.
