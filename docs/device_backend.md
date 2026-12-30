# CPU and Apple MPS backend

`DeviceBackend` selects `cpu`, `mps`, or `auto`. CPU remains the default.
`auto` selects MPS only when both `torch.backends.mps.is_built()` and
`torch.backends.mps.is_available()` are true; otherwise it selects CPU.
An explicit unavailable MPS request raises an error. Unsupported MPS
operations fail with a device-specific error and require a **new CPU run**.
MemFlow does not enable PyTorch's implicit operation fallback or retry a
partially executed GPT-2 token, which could corrupt KV history.

## Materialization and execution

TensorStorage retains CPU-compatible safetensors files. MemoryManager loads
the stored representation and moves each required resident weight to the
selected compute device. Eviction releases its managed reference. The same
logical managed budget governs CPU or MPS resident weights, resident KV blocks,
and in-flight reservations in unified engine sessions; it does not cap total
process memory. Quantized INT8/FP16 weights retain their storage
representation in the cache and convert to the requested computation dtype
on the selected device. INT8 is **dequantized before computation**; this is
not an INT8 MPS matrix-multiplication implementation. Temporary dequantized
weights, activations, MPS allocator overhead, and temporary reconstructed KV
attention tensors are outside the managed capacity. Resident KV blocks are
inside it when attached to the memory manager.

`LayerExecutor` moves its input once and times each layer after MPS
synchronization. GPT-2 moves token IDs, masks, and block weights to MPS and
synchronizes for token and block timings. Tied embedding/LM-head weights keep
one storage ID. Optional KV blocks remain CPU/disk-backed; retrieved history
is transferred to MPS for attention. That extra traffic can outweigh
incremental decoding savings for small sequences. Sampling uses CPU logits
for seeded and non-greedy generation, then transfers the chosen token back.
No CUDA or custom kernel is required.

The predictive scheduler estimates load time from observed storage
throughput, measured CPU-to-MPS transfer time, and measured dequantization
time. AdaptivePolicy's reload observation includes completed transfer time.
The dynamic budget monitor reads macOS-compatible `psutil` available memory
and process RSS. For an active MPS manager it also records PyTorch driver
allocation and uses the **maximum**, not the sum, of RSS and MPS driver
allocation as a conservative allocation-pressure signal. The controller
smooths the lower of available-memory ratio and remaining allocation-pressure
ratio before applying its hysteresis and cooldown. This is best-effort and
cannot prevent system OOM.

## Memory metrics

- `managed_cpu_bytes` and `managed_mps_bytes`: logical resident weight bytes
  held by MemFlow on each selected device; only one is nonzero for a manager.
- `process_rss`: sampled process resident bytes from `psutil`.
- `mps_allocated_bytes`: `torch.mps.current_allocated_memory()`, when exposed.
- `mps_driver_allocated_bytes`: `torch.mps.driver_allocated_memory()`, when
  exposed; includes allocator/driver allocations beyond live tensors.
- `mps_recommended_max_bytes`: PyTorch's recommended MPS working-set maximum,
  **not** a measurement of currently free memory.
- `mps_available` and `mps_active`: boolean telemetry values. `/api/system`
  also reports CPU and MPS availability.

`GenerationMetrics` also returns the resolved device, per-device logical
managed-weight peak, and available MPS allocation counters. Each
`LayerExecutionStats` entry identifies its device.

CPU and MPS use shared physical unified memory on Apple Silicon. RSS,
managed-byte counters, and MPS allocator counters overlap and must not be
added as independent memory pools. MPS allocator counters are process-level,
not exclusive to MemFlow's managed weights. Unsupported counters are marked
unavailable in the API, not reported as zero.

## Commands and comparison

```bash
memflow infer "MemFlow is" --device auto --budget-bytes 268435456
memflow compare-devices --model-size tiny --budget-bytes 1048576 \
  --warmups 2 --repeats 5 --output results/device-comparison.json
```

The comparison command uses identical seeded sequential-model weights and
inputs, the same budget/policy/prefetch settings, warm-ups, synchronized
measurements, and separate CPU/MPS processes. It reports measured latency,
sampled RSS, logical managed peak, MPS allocator readings, and maximum output
difference. On systems without MPS it reports MPS unavailable and keeps the
CPU result. These small-model measurements do not establish GPT-2 performance
or a general speed advantage. The repository's older benchmark artifacts
remain CPU-only and are not relabeled as MPS results.
The local tiny-model run cited in the README is recorded in
[mps_device_comparison.json](mps_device_comparison.json).
