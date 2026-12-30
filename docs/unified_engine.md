# Unified inference engine

`MemFlowEngine` is the supported one-model, one-generation orchestration interface for GPT-2. It owns a `GPT2Adapter` and delegates tensor ingestion, layer execution, quantization, graph construction, scheduling, and KV operations to existing components. `LayerExecutor`, `GPT2Adapter`, and lower-level APIs remain available.

## Lifecycle

1. `EngineConfig.for_profile(name)` selects a validated preset. Individual settings can be changed with `.updated({...})`. The `custom` profile starts with balanced defaults and is meant for explicit overrides.
2. `initialize(model_id)` resolves a local checkpoint or downloads the requested GPT-2 checkpoint for CLI use. The adapter streams weights into a temporary `TensorStorage`; the complete checkpoint is not retained as a second model in RAM. The engine applies policy, device, quantization, scheduler, prefetch, KV, and optional dynamic-budget settings.
3. `generate(prompt, ...)` or `generate_ids(input_ids, ...)` runs one generation. Token callbacks emit structured events. At token boundaries, the dynamic controller may adjust managed capacity and ask the scheduler to cancel speculative work when needed.
4. `stop()` requests cooperative cancellation at the next generation boundary. Call `close()` after generation returns, or use a context manager. Cleanup closes background workers, clears KV blocks, detaches shared accounting, and removes temporary storage. Closing during an active generation raises an error; wait for it to finish first.

Profiles are configuration starting points, **not** benchmark rankings:

| Profile | Managed capacity | Policy | Scheduling | KV | Storage |
|---|---:|---|---|---|---|
| Balanced | 256 MiB | Adaptive | off | off | FP32 |
| Memory-saving | 128 MiB, adaptive 64–128 MiB | Adaptive | on, no background prefetch | on, 32 MiB KV limit | INT8 where supported |
| Low-latency | 512 MiB | LRU | lookahead 2, prefetch depth 2 | on, 128 MiB KV limit | FP32 |
| Custom | balanced defaults | configurable | configurable | configurable | configurable |

When dynamic budget mode is enabled without explicit bounds, the engine uses half and twice the initial capacity as its minimum and maximum. The names describe choices, not measured improvements. Explicit MPS requests fail when unavailable; `auto` uses CPU when MPS is unavailable. Unsupported MPS operations report an error so callers can start a new CPU session. The API only accepts discovered local checkpoints, while CLI/Python may download a named GPT-2 checkpoint.

## Component decisions and memory

The execution graph supplies tensor order and lifetimes to the existing scheduler and AdaptivePolicy. The scheduler requests speculative transfers through `Prefetcher`, which must obtain a manager reservation before starting work. Rejected reservations do not become scheduling decisions. Reactive loading remains available when predictions or prefetching are disabled. Weight eviction never selects pinned tensors. The KV manager shares the manager lock and offloads complete disk-backed blocks before weights need capacity; attention history is retained on disk, not discarded. Dynamic budget changes use the same manager and notify the scheduler.

`SharedMemoryAccounting.snapshot()` reports resident weights, resident KV blocks, in-flight reservations, managed total, and available managed capacity. KV blocks are CPU resident even when weight computation uses MPS. These are logical managed allocations and must not be summed with process RSS. MPS allocator metrics overlap physical unified memory on Apple Silicon. Temporary attention concatenation, activations, quantized dequantization buffers, storage ingestion, and runtime allocations are outside this budget. OS memory pressure control is best effort and cannot prevent all OOM events. Logical storage I/O counters are not physical SSD reads.

`metrics_snapshot()`, `memory_snapshot()`, `execution_state()`, and `events()` expose structured state. Events and scheduler timelines are bounded or truncated at the API boundary; callbacks run from the worker thread. The FastAPI `/api/engine` endpoint reports the same engine state, while existing `/api/config`, `/api/memory`, `/api/metrics`, `/api/execution`, and `/ws/metrics` remain available. API requests cannot provide arbitrary checkpoint paths.

## Usage

```bash
python -m pip install -e '.[gpt2,api]'
memflow infer "MemFlow is" --optimization-profile balanced --max-new-tokens 8
memflow infer "MemFlow is" --optimization-profile memory-saving --device cpu
memflow infer "MemFlow is" --prefetch-depth 2 --scheduling-lookahead 2
python -m uvicorn memflow.api.app:app --host 127.0.0.1 --port 8000
```

No Phase 23 profile performance claim is made. Existing benchmark artifacts were produced before this orchestration layer and should be labeled accordingly.
