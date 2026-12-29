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

The memory manager accepts `policy="fifo"`, `policy="lru"`, or
`policy="lfu"`.
