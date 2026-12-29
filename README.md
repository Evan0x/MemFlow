# MemFlow

MemFlow is a focused Python package for running CPU tensor workloads when a complete model or tensor set should not remain resident in RAM. It stores tensors as safe, disk-backed `safetensors`, enforces a configurable resident memory budget, and loads parameters on demand.

## Problem

Model parameters can exceed application memory even when only a small portion is needed at one time. MemFlow separates durable tensor storage from the resident cache, then uses pluggable eviction and optional background prefetching for supported sequential workloads.

## Architecture

```mermaid
flowchart LR
    CLI[Argparse CLI] --> Exec[LayerExecutor / GPT2Adapter]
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
memflow benchmark --output-dir benchmark-results --model-size tiny --budget-bytes 65536
```

Direct API use:

```python
from memflow import MemoryManager, TensorStorage

manager = MemoryManager(64 * 1024 * 1024, TensorStorage("tensor-storage"), policy="lru")
tensor_id = manager.register(tensor)
value = manager.retrieve(tensor_id)
manager.release(tensor_id)
```

## Memory algorithms

FIFO evicts the oldest resident tensor; LRU evicts the least recently accessed; LFU evicts the least frequently accessed. `AdaptivePolicy` scores normalized frequency, measured reload cost, execution-order urgency, and tensor size. Pinned tensors are never eviction candidates. Prefetching is optional and bounded by configured depth and cache capacity.

See [docs/architecture.md](docs/architecture.md), [docs/adaptive_policy.md](docs/adaptive_policy.md), and [docs/gpt2_integration.md](docs/gpt2_integration.md).

## Benchmark results

No benchmark results are committed to this release. Run the benchmark command on the target machine to produce actual CSV, JSON, and PNG measurements. Logical storage-layer byte counters do not prove physical SSD reads because the OS may serve data from cache. Use [docs/benchmark_report.md](docs/benchmark_report.md) and [docs/technical_report.md](docs/technical_report.md) for reporting.

## Hardware requirements

MemFlow currently targets CPU execution. Required RAM depends on activations and the cache budget; disk space must hold checkpoints and tensor files. GPT-2 weights require network access on first use unless already cached locally.

## Limitations

GPT-2 is the only real Transformer architecture supported. Generation recomputes the prompt each step and does not retain a KV cache. Cache budgets cover managed parameters only; activations, KV state, and Python/PyTorch runtime overhead are excluded. The adaptive policy is experimental and has not been claimed superior without benchmark evidence. GPU execution, universal model compatibility, and cloud infrastructure are not implemented.

## Future development

Future work may include KV-cache management, broader architecture adapters, activation-aware budgeting, stronger workloads, and evidence-based policy tuning. These are outside version 0.1.0.

See [RELEASE_NOTES.md](RELEASE_NOTES.md) and [LICENSE](LICENSE).
