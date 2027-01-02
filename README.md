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

## Inference request queue (v0.3.0 foundation)

The optional API now accepts bounded FIFO requests at `POST /api/requests`,
reports request lifecycle and timing at `GET /api/requests` and
`GET /api/requests/{request_id}`, and supports cooperative cancellation at
`POST /api/requests/{request_id}/cancel`. The console Overview includes the
live queue and per-request timing metrics. Set `MEMFLOW_MAX_QUEUE_CAPACITY`
before starting the API (default: 16 waiting requests) and
`MEMFLOW_MAX_CONCURRENT_SESSIONS` (default: 2). Compatible requests share one
loaded model and can run an actual padded GPT-2 forward for several requests
in one prefill or decode iteration. Forward passes remain serialized within
the process. Admission estimates
context and a request workspace or projected KV footprint against configured
capacity.
These estimates are conservative planning signals and do not cap total RSS,
activations, tokenizer allocations, or runtime overhead.

The same local FastAPI process also exposes OpenAI-compatible `/v1/models` and
`/v1/completions` routes for discovered GPT-2 checkpoints, including SSE streaming.
Chat completions are disabled because these checkpoints have no chat template.
Multiple local GPT-2 checkpoints load on demand and share a configurable managed
memory quota; model engines, weights, KV pools, and prefix caches remain isolated.
See [docs/api.md](docs/api.md) for request schemas, event names, and limits,
[docs/concurrency.md](docs/concurrency.md) for session scheduling,
[docs/continuous_batching.md](docs/continuous_batching.md) for batching modes and metrics,
[docs/request_scheduling.md](docs/request_scheduling.md) for request-level policies, chunked prefill, and API controls,
and [docs/release_notes_v0.3.0.md](docs/release_notes_v0.3.0.md) for this
release's changes.

The React/Vite Console can also be deployed as a static Vercel project. Its
Demo Mode works with no API configuration; see
[docs/vercel_deployment.md](docs/vercel_deployment.md) for exact project and
environment settings.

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

Open the URL printed by the launcher. The launcher binds both services to
localhost by default and stops the backend when the frontend process exits.
Override bind addresses with `MEMFLOW_API_HOST` and `MEMFLOW_FRONTEND_HOST`,
and ports with `MEMFLOW_API_PORT` and `MEMFLOW_FRONTEND_PORT`. To build the
production frontend, run `cd frontend && npm run build`.

The Console opens in offline **Demo Mode** with replay controls for verified
local inference recordings and the existing measured benchmark artifacts. Switch
to **Live Mode** to connect to FastAPI. Record new sessions with
`scripts/record_demo.py`; details, privacy filtering, available scenarios, and
limitations are in [docs/demo_mode.md](docs/demo_mode.md). GPT-2-tiny is a
random-weight infrastructure fixture, not an instruction-tuned chat model.

## Production readiness and public demo

Copy `.env.example` to `.env` and set the values for the deployment. The shell
launcher does not read `.env` automatically; load it with `set -a; source .env;
set +a` before starting. `frontend/.env.example` documents the optional frontend
API base URL. `MEMFLOW_CORS_ORIGINS` is an exact comma-separated allowlist; it
has no wildcard default. The launcher supplies its frontend origin for local
use. Configure HTTPS and a trusted reverse proxy before public exposure.

`PUBLIC_DEMO_MODE=true` enables conservative caps, restricts models to the exact
IDs in `MEMFLOW_APPROVED_MODEL_IDS`, disables prefix caching and administrative
writes, and scopes request history and details to a random HttpOnly browser
session cookie. It also hides global request identifiers and model filesystem
paths. Rate limits and in-memory ownership state apply per process; they reset
on restart and do not coordinate across workers. Keep one worker and do not
trust forwarded client IP headers unless a trusted proxy sets them safely.

The API only loads already-present local GPT-2 safetensors checkpoints. Public
HTTP requests cannot provide filesystem paths or trigger model downloads.
Readiness reports 503 when there are no locally registered checkpoints. Resource
quotas and admission estimates are not operating-system memory caps: process RSS,
PyTorch workspaces, and allocator behavior can exceed managed-memory accounting.
See [docs/security_and_deployment.md](docs/security_and_deployment.md) for
limits, the manual smoke commands, and known deployment blockers.

## Docker

The Linux CPU backend image, approved startup-only model download, health
checks, and local frontend/backend Compose workflow are documented in
[docs/container.md](docs/container.md). Build with `docker build -t memflow-api:local .`
and start the local stack with `docker compose up --build`. Model checkpoints
are mounted or downloaded at startup and are never copied into the image.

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
Exact-token prefix reuse is opt-in and documented in [docs/prefix_cache.md](docs/prefix_cache.md).
Fixed-capacity physical blocks, per-sequence block tables, copy-on-write
sharing, and memory accounting are described in
[docs/paged_kv_allocator.md](docs/paged_kv_allocator.md). GPT-2 still
reconstructs contiguous attention history with PyTorch operations.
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

## v0.2.0 release evaluation

The release suite ran on 2026-12-30 using Python 3.13.12, PyTorch 2.16.0,
macOS 27.3.1, an arm64 Apple Silicon Mac with 10 logical CPUs and 16 GiB
unified memory. It used one warm-up and three measured repeats per isolated
configuration. All runs used the same randomly initialized, tiny GPT-2
checkpoint (2 blocks, width 32), eight input tokens, greedy decoding, and
three repeats; the KV growth cases used target lengths 16, 32, and 64. The
historical code was extracted from the actual `v0.1.0` tag
(`9a15691bcfd3e99f8cb93b87892010d3daeb5f44`). MPS was available and measured.
The v0.2 source tree had local changes when measured; this is recorded in the
JSON metadata. This is a runtime mechanics experiment, not a model-quality
evaluation.

| Matched CPU run | Generation latency | TTFT | Tokens/s | End-to-end incl. model load | Peak RSS | Peak managed cache |
|---|---:|---:|---:|---:|---:|---:|
| Standard Transformers | 1.86 ms | 0.23 ms | 4,908 | 998.5 ms | 355.2 MB | n/a |
| MemFlow v0.1.0 tag | 13.25 ms | 1.62 ms | 690 | 498.7 ms | 254.2 MB | 49.6 KiB |
| MemFlow v0.2.0 engine | 14.34 ms | 1.77 ms | 559 | 531.1 ms | 258.9 MB | 49.6 KiB |

On this tiny CPU workload, v0.2 generation latency was about 8% higher than
the tagged v0.1 adapter; standard in-memory Transformers was faster. Every
matched greedy output agreed token-for-token. The v0.2 Balanced profile
measured 15.36 ms; Memory-saving measured 37.55 ms and Low-latency measured
38.32 ms. Those profile names do not describe results on this workload.

Reactive scheduling measured 14.61 ms, predictive scheduling without prefetch
14.89 ms, and predictive scheduling with prefetch 15.70 ms. Scheduling added
about 0.25 ms and 0.52 ms respectively; prefetch waiting was about 0.08 ms and
the observed prefetch hit rate was 6.45%. Fixed budget measured 14.26 ms;
adaptive budget measured 15.20 ms and made no adjustment because available
system memory stayed near 24%, within the controller hysteresis band.

FP16 and INT8 reduced peak managed weight bytes from 49.6 KiB to 24.8 KiB and
12.5 KiB. Their mean tensor reconstruction errors were 8.04e-7 and 3.03e-5;
their measured latencies (15.10 ms and 14.47 ms) did not improve on the FP32
14.32 ms run. All generated token sequences matched the standard output in
this tiny sample. With KV enabled, resident/logical KV storage grew from 7.5
KiB at sequence length 16 to 15.5 KiB at 32 and 31.5 KiB at 64. Generation
latency also rose with sequence length; the tested KV implementation was
slower than the KV-disabled run at length 16.

On the same tiny model, v0.2 CPU measured 14.61 ms and MPS 67.48 ms. MPS
standard Transformers measured 10.63 ms. MPS did not accelerate this workload;
v0.2 sampled peak RSS was 470.5 MB on MPS and 258.8 MB on CPU. MPS allocator
metrics are reported separately and overlap unified process memory.

The full 23-row CSV/JSON dataset and generated latency, throughput, RSS,
managed-memory, and memory-throughput charts are in
`benchmark-results/budget-v0.2.0-release/`. The console Benchmarks page reads
these local artifacts. Reproduce the run with the command below. Logical file
byte counts remain storage-layer counters and do not represent verified SSD
traffic. Details and limitations are in [docs/technical_report.md](docs/technical_report.md).

```bash
memflow benchmark --suite release --output-dir benchmark-results/budget-v0.2.0-release \
  --budget-bytes 262144 --warmups 1 --repeats 3 --prompt-tokens 8 \
  --new-tokens 8 --kv-lengths 16 32 64 --include-mps
```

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

## Local serving load benchmark (v0.3.0)

The `serving` suite uses locally registered GPT-2 checkpoints and MemFlow's
request manager, batching engine, model registry, model manager, and global
memory coordinator. It does not call an external model API. Create the second,
small random-weight GPT-2 compatibility fixture from the existing local
tokenizer, then run the five-repeat workload:

```bash
python3 scripts/create_tiny_gpt2_checkpoint.py models/gpt2-tiny \
  --tokenizer-from models/gpt2 --seed 3100
python -m memflow.cli benchmark --suite serving --model models/gpt2 \
  --output-dir benchmark-results-serving --concurrency-levels 1,2,4,8,16 \
  --requests 16 --prompt-tokens 32 --new-tokens 2 --warmups 2 --repeats 5 \
  --timeout-seconds 180 --batch-token-budget 512
```

`--load-mode fixed` queues a bounded burst for each concurrency level. A
2 requests/second controlled-arrival case is also included; use
`--load-mode rate --arrival-rate N` to apply a rate to the concurrency sweep.
The command writes `results.json`, repeat-level `results.csv`, aggregated
`results_summary.csv`, and two PNG charts. JSON summaries include mean, median,
standard deviation, and P50/P95/P99 latency statistics. The tiny checkpoint is
randomly initialized for architecture and routing checks; it is not a useful
language model. The local Console Benchmarks page reads these artifacts when
the API is running. See
[docs/benchmark_report.md](docs/benchmark_report.md) for measured findings and
unsupported comparisons. Results are from one machine and these two local
checkpoints; they do not establish superiority over production serving systems.

The five-repeat CPU sweep measured mean throughput of **20.9, 33.3, 53.7,
74.6, and 77.9 tokens/s** at concurrency 1, 2, 4, 8, and 16. On the matched
unique-prompt case, sequential/static/continuous FIFO measured **19.2/51.3/47.7
tokens/s**; adaptive continuous measured **48.2 tokens/s**. The identical
repeated-prefix case measured **53.7 tokens/s** with caching and **40.7** with
caching disabled. The cold second-model switch request averaged **116.8 ms**;
the warm switch back averaged **101.8 ms**. The global coordinator assigned
512 MiB quota to each model; measured managed use after requests was 1.14 MiB,
separate from the 1.25 GiB multi-model process RSS peak. These are local sample
results, not general performance guarantees.
