# MemFlow 0.1.0

Initial open-source release.

Highlights:

- Disk-backed safe tensor storage with persistent metadata.
- Budgeted resident tensor management with FIFO, LRU, LFU, and experimental adaptive eviction policies.
- Optional threaded prefetching for sequential execution.
- Sequential Linear/activation execution and GPT-2-specific CPU integration.
- Reproducible isolated-process benchmarking with CSV, JSON, and Matplotlib output.
- Argparse CLI commands for profiling, inference, and benchmarking.

Known limitations:

- CPU-only; no GPU support is claimed.
- GPT-2 is the only supported real Transformer architecture.
- GPT-2 generation does not retain a KV cache.
- Cache budgets exclude activations and runtime overhead.
- Local benchmark artifacts are generated under ignored `benchmark-results/`
  directories; users should rerun measurements on their own hardware.
