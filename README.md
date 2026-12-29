# MemFlow

MemFlow Phase 1 provides a small Python package for inspecting PyTorch tensors
and reporting process memory usage.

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

This phase intentionally does not include storage, eviction, prefetching, or
model execution.
