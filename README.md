# MemFlow

MemFlow is a focused Python package for running CPU and supported Apple MPS tensor workloads when a complete model or tensor set should not remain resident in memory. It stores tensors as safe, disk-backed `safetensors`, enforces a configurable resident memory budget, and loads parameters on demand.

## Problem

Model parameters can exceed application memory even when only a small portion is needed at one time. MemFlow separates durable tensor storage from the resident cache, then uses pluggable eviction and optional background prefetching for supported sequential workloads.

## Architecture

```mermaid
flowchart LR
    CLI[CLI / FastAPI] --> Engine[MemFlowEngine]
    Engine --> Exec[GPT2Adapter]
    Engine --> Account[Shared managed accounting]
    Engine --> Budget[DynamicBudgetController]
    Exec --> Graph[ExecutionGraph / Scheduler]
    Exec --> KV[KVCacheManager]
    Exec --> Quant[QuantizationManager]
    Exec --> Device[CPU / Apple MPS backend]
    Exec --> MM[MemoryManager]
    MM --> Policy[FIFO / LRU / LFU / AdaptivePolicy]
    MM --> PF[Prefetcher]
    MM --> Store[TensorStorage]
    Store --> Disk[(Local safetensors + index.json)]
    MM --> RSS[Process RSS profiler]
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install -e '.[all]'  # GPT-2 and chart support
```

## Quick start

```bash
memflow profile
memflow infer "MemFlow is" --budget-bytes 268435456 --policy adaptive --prefetch-depth 2
memflow infer "MemFlow is" --optimization-profile memory-saving --max-new-tokens 8
memflow benchmark --output-dir benchmark-results --model-size tiny --budget-bytes 65536
```

Direct API use:

```python
import torch

from memflow import MemoryManager, TensorStorage

tensor = torch.zeros(1024, dtype=torch.float32)
manager = MemoryManager(64 * 1024 * 1024, TensorStorage("tensor-storage"), policy="lru")
tensor_id = manager.register(tensor)
value = manager.retrieve(tensor_id)
manager.release(tensor_id)
```

Unified GPT-2 interface:

```python
from memflow import EngineConfig, MemFlowEngine

with MemFlowEngine(EngineConfig.for_profile("balanced")) as engine:
    engine.initialize("gpt2")
    text, generation = engine.generate("MemFlow is", max_new_tokens=8)
    print(text, generation.tokens_per_second)
    print(engine.memory_snapshot())
```

See [docs/unified_engine.md](docs/unified_engine.md) for profiles, lifecycle, feature controls, and accounting.

## MemFlow Console

The optional local console displays live process and managed cache memory,
execution plans, inference sessions, optimization settings, and recorded
benchmark artifacts. It uses the existing MemFlow engine through FastAPI and
works without an external API or paid service. Node.js and npm are needed for
the frontend; the Python CLI continues to work independently.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[api,gpt2]'
cd frontend && npm ci && cd ..
bash scripts/console.sh
```

Open `http://127.0.0.1:5173`. The launcher binds both services to localhost
and stops the backend when the frontend process exits. Override ports with
`MEMFLOW_API_PORT` and `MEMFLOW_FRONTEND_PORT`. To build the production frontend,
run `cd frontend && npm run build`.

Generation needs a complete local GPT-2 safetensors checkpoint in
`models/<name>/` or the Hugging Face cache. The console lists missing models as
unavailable and does not download weights. Place benchmark artifacts in the
existing `benchmark-results*/` directories to view recorded comparisons.

See [docs/console.md](docs/console.md) for dashboard architecture, telemetry
semantics, a demonstration walkthrough, and instructions for capturing actual
screenshots and video. Endpoint details are in [docs/api.md](docs/api.md).

## Memory algorithms

FIFO evicts the oldest resident tensor; LRU evicts the least recently accessed; LFU evicts the least frequently accessed. `AdaptivePolicy` scores normalized frequency, measured reload cost, execution-order urgency, and tensor size. Pinned tensors are never eviction candidates. Prefetching is optional and bounded by configured depth and cache capacity.

See [docs/architecture.md](docs/architecture.md), [docs/adaptive_policy.md](docs/adaptive_policy.md), and [docs/gpt2_integration.md](docs/gpt2_integration.md).

Execution graph and tensor lifetime planning are described in
[docs/execution_graph.md](docs/execution_graph.md). Supported executors can
export a plan as JSON with `export_execution_plan(path)`.

Predictive scheduling and its fallback behavior are documented in
[docs/predictive_scheduling.md](docs/predictive_scheduling.md). Schedules can be
exported with `export_schedule(path)`.

Dynamic fixed/adaptive cache budgets are documented in
[docs/dynamic_budget.md](docs/dynamic_budget.md). Budget monitoring is
best-effort and does not guarantee prevention of operating-system OOM events.

KV-cache management is opt-in and documented in [docs/kv_cache.md](docs/kv_cache.md).
Full-context GPT-2 inference remains the default; `--kv-cache` enables the
incremental block-based cache.

Optional FP32/FP16/INT8 storage representations are documented in
[docs/quantization.md](docs/quantization.md). Quantized storage does not imply
faster computation because dequantization and temporary allocations are
measured separately.

The optional local FastAPI telemetry layer is documented in
[docs/api.md](docs/api.md) and is installed with `memflow[api]`.

For conceptual comparisons with Accelerate, FlexGen, DeepSpeed ZeRO-Inference,
and llama.cpp, see [docs/comparison.md](docs/comparison.md). No cross-runtime
performance claim is made without matched local measurements.

## Benchmark results

Measured locally on 2026-12-29 using the existing benchmark runner. The run
used the tiny model, batch size 8, seed 1234, 2 warm-ups, 5 measured repeats,
and sequential/repeated/irregular workloads. Each configuration ran in a
separate spawned process. Values below are averages over the three workloads;
RSS is sampled process RSS, and managed memory is logical tensor-cache bytes.

Hardware: Apple Silicon arm64 Mac (`Mac16,12`), 10 logical CPUs, 16 GB RAM,
macOS 27.3.1, Python 3.13.12, PyTorch 2.16.0.

| Budget | Policy | Prefetch | Latency (ms) | Throughput (infer/s) | Peak RSS (MB) | Managed peak (B) | Hit rate | I/O wait (ms) | Evictions |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8 KiB | Standard | off | 0.009 | 112,832 | 219.4 | 0 | n/a | 0.000 | 0 |
| 8 KiB | FIFO | off/on | 0.346 / 0.434 | 2,929 / 2,307 | 220.8 / 221.1 | 4,224 | 0 / .333 | 0 / 0.930 | 0 |
| 8 KiB | LRU | off/on | 0.314 / 0.423 | 3,185 / 2,371 | 220.8 / 221.0 | 4,224 | 0 / .333 | 0 / 1.057 | 0 |
| 8 KiB | LFU | off/on | 0.350 / 0.438 | 2,872 / 2,285 | 220.6 / 221.2 | 4,224 | 0 / .333 | 0 / 1.121 | 0 |
| 8 KiB | Adaptive | off/on | 0.319 / 0.449 | 3,141 / 2,250 | 220.5 / 221.0 | 4,224 | 0 / .333 | 0 / 1.104 | 0 |
| 16 KiB | Standard | off | 0.009 | 113,154 | 219.1 | 0 | n/a | 0.000 | 0 |
| 16 KiB | FIFO | off/on | 0.325 / 0.420 | 3,096 / 2,380 | 220.8 / 221.2 | 4,224 | 0 / .333 | 0 / 1.115 | 0 |
| 16 KiB | LRU | off/on | 0.309 / 0.410 | 3,237 / 2,439 | 220.6 / 221.1 | 4,224 | 0 / .333 | 0 / 1.088 | 0 |
| 16 KiB | LFU | off/on | 0.321 / 0.413 | 3,118 / 2,422 | 220.5 / 221.2 | 4,224 | 0 / .333 | 0 / 1.101 | 0 |
| 16 KiB | Adaptive | off/on | 0.303 / 0.400 | 3,304 / 2,502 | 220.6 / 221.0 | 4,224 | 0 / .333 | 0 / 1.146 | 0 |
| 64 KiB | Standard | off | 0.009 | 113,158 | 219.1 | 0 | n/a | 0.000 | 0 |
| 64 KiB | FIFO | off/on | 0.300 / 0.423 | 3,329 / 2,372 | 220.7 / 221.1 | 4,224 | 0 / .333 | 0 / 1.136 | 0 |
| 64 KiB | LRU | off/on | 0.306 / 0.400 | 3,270 / 2,501 | 220.6 / 220.9 | 4,224 | 0 / .333 | 0 / 1.171 | 0 |
| 64 KiB | LFU | off/on | 0.304 / 0.409 | 3,291 / 2,446 | 220.6 / 220.8 | 4,224 | 0 / .333 | 0 / 1.097 | 0 |
| 64 KiB | Adaptive | off/on | 0.307 / 0.411 | 3,262 / 2,436 | 220.7 / 221.0 | 4,224 | 0 / .333 | 0 / 1.132 | 0 |

Raw measured artifacts are in `benchmark-results/budget-8192/`,
`benchmark-results/budget-16384/`, and `benchmark-results/budget-65536/`, with
CSV, JSON, and PNG charts in each directory. The tiny model's largest layer is
4,224 logical bytes, so all selected budgets fit one layer and produce zero
evictions; these results do not establish policy superiority. Logical
storage-layer byte counters do not prove physical SSD reads because the OS may
serve data from cache. TTFT is not applicable to this non-autoregressive
benchmark.

The prefetch scheduling optimization and before/after analysis are documented
in [docs/performance_optimization.md](docs/performance_optimization.md). It
improved prefetch-enabled latency in this run, but did not reduce bytes read or
demonstrate a universally superior eviction policy.

## Hardware requirements

Required memory depends on activations and the cache budget; disk space must hold checkpoints and tensor files. The CLI can download GPT-2 weights on first use. The local dashboard uses only checkpoints already present in `models/<name>/` or the Hugging Face cache.
CPU is the default. Apple MPS execution requires an Apple Silicon Mac with a
PyTorch build reporting MPS available. The `auto` device selects MPS when
available and CPU otherwise. Explicit MPS requests fail when unavailable.
Both devices use the same physical unified memory on Apple Silicon. See
[docs/device_backend.md](docs/device_backend.md) for metrics and limitations.

```bash
memflow infer "MemFlow is" --device mps --budget-bytes 268435456
memflow compare-devices --model-size tiny --budget-bytes 1048576 \
  --warmups 2 --repeats 5 --output results/device-comparison.json
```

An actual local comparison on 2026-12-29 used an Apple Silicon Mac with 16 GB
unified memory, macOS 27.3.1, Python 3.13.12, and PyTorch 2.16.0. The same
tiny sequential model, weights, input, FIFO policy, 1 MiB weight budget,
batch size 8, two warm-ups, and five measured runs were used in separate
processes. Synchronized mean inference latency was **0.748 ms on CPU** and
**6.264 ms on MPS**; sampled peak RSS was **221.2 MB** and **389.9 MB**,
respectively. Maximum output difference was **2.98e-8**. This tiny workload
is dominated by transfer and launch overhead and does not predict GPT-2 or
larger-model performance. No MPS speedup is claimed.
The [measured JSON record](docs/mps_device_comparison.json) includes the full
settings, environment, and unrounded values.

## Limitations

GPT-2 is the only real Transformer architecture supported by the unified engine. Generation recomputes the full context by default; an optional block-based KV cache supports incremental decoding. The unified managed budget covers resident weights, resident KV blocks, and in-flight weight reservations. It excludes activations, temporary attention tensors, dequantization buffers, checkpoint ingestion, and Python/PyTorch runtime overhead; it is not an RSS limit or an OOM guarantee. The earlier benchmark numbers above predate the unified engine and do not measure its profiles. The adaptive policy is experimental and has not been claimed superior without benchmark evidence. CUDA, universal model compatibility, and cloud infrastructure are not implemented. Unsupported MPS operations fail with an explicit instruction to rerun on CPU.

## Future development

Future work may include broader architecture adapters, activation-aware budgeting, stronger workloads, and evidence-based policy tuning.

See [RELEASE_NOTES.md](RELEASE_NOTES.md) and [LICENSE](LICENSE).
