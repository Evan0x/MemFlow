# MemFlow architecture

MemFlow keeps its execution components separate and adds a shared-model
`MemFlowEngine` orchestration layer for GPT-2. The engine validates a profile,
owns model and worker lifetimes, and exposes shared accounting and structured
metrics to the CLI and FastAPI. The underlying components remain reusable:

1. `TensorStorage` writes one tensor per safetensors file and maintains a JSON index containing shape, dtype, device, sizes, and creation time.
2. `MemoryManager` tracks registered tensors, enforces a logical-byte budget, and drops tensor references when offloading.
3. `EvictionPolicy` implementations select eligible unpinned victims. The adaptive policy is storage-independent and receives observed reload costs.
4. `LayerExecutor` and `GPT2Adapter` materialize only parameters needed for the current operation. `Prefetcher` optionally loads upcoming sequential parameters.
5. `DeviceBackend` selects CPU (default) or available Apple MPS, transfers managed tensors, synchronizes measured work, and reports available MPS allocator counters.

For engine-managed GPT-2 generation, resident weights, resident KV blocks, and
in-flight transfer reservations share one logical managed capacity. The budget
is separate from process RSS. Activations, temporary workspace, tokenizer
memory, and Python/PyTorch runtime allocations are not managed by this
capacity. On Apple Silicon, CPU and MPS use the same physical unified memory;
see [device_backend.md](device_backend.md) and [unified_engine.md](unified_engine.md).

KV sequence tables reference reusable physical slots through `KVBlockPool`.
Shared slots use reference counts and copy-on-write for partial tails. The
pool's physical resident capacity enters shared accounting once, while
contiguous attention materialization is measured separately. See
[paged_kv_allocator.md](paged_kv_allocator.md).

`RequestManager` and `ContinuousBatchingEngine` use a separate request-level
policy to choose admission and iteration order. The tensor-level
`PredictiveScheduler` still controls model-weight prefetch. Request preemption
occurs only between completed forwards; [request_scheduling.md](request_scheduling.md)
describes policies, chunked prefill, and memory limits.

## Release evaluation path

The release benchmark suite extends `memflow/benchmark.py`; it does not create
a separate runtime or alter engine configuration. Each benchmark row runs in
an isolated process and records its settings alongside measurements. Standard
Transformers keeps a full GPT-2 model resident, the historical row imports
`GPT2Adapter` from an archive of the v0.1.0 Git tag, and v0.2 rows construct
`MemFlowEngine` with the chosen profile or ablation. The suite uses one local
synthetic checkpoint and deterministic token IDs to compare runtime behavior.
It samples process RSS separately from logical managed allocations and MPS
allocator counters. CSV/JSON and charts are written to a local ignored
`benchmark-results/budget-*` directory, which the read-only API exposes to the
Benchmarks page. Logical TensorStorage byte counters are never labeled as
physical disk traffic. See [technical_report.md](technical_report.md) for the
current measurements and their limitations.

## Request queue lifecycle

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI
    participant Queue as Bounded FIFO RequestQueue
    participant Manager as RequestManager
    participant Engine as MemFlowEngine
    Client->>API: POST /api/requests
    API->>API: Resolve local model, tokenize, estimate request memory
    API->>Queue: Enqueue or reject (capacity/admission)
    API-->>Client: 202 + request ID
    Queue->>Manager: FIFO dequeue
    Manager->>Engine: Reuse model and create isolated session
    loop Iterations across admitted sessions
        Manager->>Engine: Select prefill or decode cohort
        Engine->>Engine: One padded GPT-2 forward for selected rows
        Engine-->>Manager: Row logits, tokens, metrics, cancellation
    end
    Manager-->>Client: WebSocket lifecycle and request events
```

`RequestManager` owns admission, state transitions, timing, and cancellation.
It delegates execution to the existing `MemFlowEngine`, which continues to
own the GPT-2 adapter, memory manager, scheduler, prefetcher, quantization,
and device selection. Each active session owns its KV cache, token position,
and sampler. Queue capacity counts waiting requests; the active limit is
configured separately. `ContinuousBatchingEngine` forms prefill and decode
cohorts and invokes padded forwards. The shared engine serializes whole
batch forwards. See [continuous_batching.md](continuous_batching.md).

Admission checks model context plus an estimated request footprint: projected
KV history when KV caching is enabled, otherwise a conservative one-layer
activation workspace estimate. The check compares this estimate with the
request's configured capacity, but it is not total-process memory accounting
and cannot guarantee against host memory pressure. Active cancellation uses
the session's stop event; queued cancellation removes the
request before model initialization. The manager retains a bounded request
history for API and console observability.

See [concurrency.md](concurrency.md) for memory coordination and limits.

## Serving load benchmark (v0.3.0)

`memflow benchmark --suite serving` submits locally tokenized GPT-2 requests
through `RequestManager`, `InferenceSession`, and `ContinuousBatchingEngine`.
It supports fixed queued bursts or an open-loop request arrival rate, prompt
and generation lengths, repeated or unique prompts, concurrency levels 1, 2,
4, 8, and 16, sequential/static/continuous modes, FIFO/adaptive policy, and
prefix-cache on/off. Each feasible case runs warm-ups and at least five
measured repetitions. JSON summary records include means, medians, standard
deviations, and request-level P50/P95/P99 values.
The emitted JSON retains each repeat and its exact configuration; CSV is a
flattened companion. Charts show throughput by configured concurrency and
latency by achieved request rate. The existing Console Benchmarks page reads
the local serving artifact through the read-only benchmark endpoint.

The runner registers the full local GPT-2 checkpoint and an optional tiny
random-weight GPT-2 fixture (`models/gpt2-tiny`) built by
`scripts/create_tiny_gpt2_checkpoint.py`. It exercises model switching and the
existing global memory coordinator without sharing weights or KV blocks.
It cannot compare paged KV against a non-paged allocator (the serving engine
only has paged blocks) or provide an equivalent v0.2.0 serving comparison (that
tag has no request manager or batching engine). No external baseline is
included without a matched server, model, hardware, and workload. The local results are a bounded engineering sample,
not a production-engine performance claim. See
[benchmark_report.md](benchmark_report.md) for the measured run and limits.
