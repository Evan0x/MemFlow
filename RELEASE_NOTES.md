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

## MemFlow 0.2.0

### Added

- Unified `MemFlowEngine` API and validated Balanced, Memory-saving,
  Low-latency, and Custom profiles.
- Shared managed accounting for resident weights, resident KV blocks, and
  in-flight transfer reservations.
- API and CLI controls for scheduling, prefetch, adaptive budget, quantized
  storage, KV cache, and CPU/MPS execution.
- Release benchmark suite comparing standard Transformers, the v0.1.0 tag,
  and v0.2.0, with profile, scheduling, budget, quantization, KV, and device
  measurements. JSON/CSV artifacts and charts are generated locally.
- Console metrics for end-to-end latency, scheduler overhead, device memory,
  output-token agreement, and KV/budget histories.

### Measured limitations

- The local tiny random GPT-2 workload measured v0.2 slower than the v0.1.0
  adapter and standard in-memory Transformers.
- Predictive prefetch and block KV caching increased latency in the tested
  short CPU workload. FP16/INT8 reduced managed bytes but did not improve
  measured inference speed.
- The tested MPS run was slower than CPU; no MPS acceleration claim is made.
- Benchmarks use small synthetic GPT-2 weights and three repeats. They do not
  establish behavior for pretrained GPT-2 or larger models.

See [docs/technical_report.md](docs/technical_report.md) and the ignored local
`benchmark-results/budget-v0.2.0-release/` output for methodology and actual
measurements. The adaptive policy remains experimental.
