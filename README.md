# MemFlow

MemFlow provides small Python utilities for inspecting tensors, storing them
on disk, and managing a budgeted resident tensor cache.

Tensor metadata reports both logical size (`numel * element_size`) and the
underlying storage size, which can differ for tensor views.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Run the example

```bash
python -m memflow.example
# or: memflow-example
```

Run the Phase 2 storage example with:

```bash
python -m memflow.storage_example
# or: memflow-storage-example
```

Run the Phase 3 memory manager example with:

```bash
python -m memflow.memory_example
# or: memflow-memory-example
```

Advanced eviction policies, prefetching, and model execution are intentionally
out of scope.

The memory manager accepts `policy="fifo"`, `policy="lru"`, `policy="lfu"`, or
`policy="adaptive"`. Adaptive behavior is experimental and is not claimed to
be superior without benchmark results; see `docs/adaptive_policy.md`.

Run the Phase 5 execution example with `python -m memflow.execution_example`.
The cache budget covers managed layer parameters only; activations, temporary
tensors, and PyTorch/runtime overhead are excluded.

Prefetching can be enabled with `executor.configure_prefetch(depth=2,
enabled=True)`. Call `executor.close()` when finished to shut down workers.

Run the reproducible benchmark suite with:

```bash
python -m memflow.benchmark --output-dir benchmark-results
```

It exports measured CSV/JSON data and charts. See `docs/benchmark_report.md`.

GPT-2 integration and generation are documented in
`docs/gpt2_integration.md`. It supports local/Hugging Face safetensors
checkpoints and reports generation timing and process memory.
