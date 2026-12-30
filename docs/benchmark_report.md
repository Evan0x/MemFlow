# MemFlow benchmark report

## Environment

- Date, MemFlow version, Git commit, historical baseline tag:
- Hardware/CPU:
- Operating system:
- Python:
- PyTorch:
- Model size and batch size:
- Model architecture / checkpoint source / precision:
- Device backend and available allocator/system memory metrics:
- Fixed or adaptive budget, profile, and enabled ablations:
- Memory budget:
- Warmups/repeats/seed:

## Method

Describe the identical model and inputs, cold/warm-cache setup, workload
(sequential, repeated, or irregular), and process isolation used.

## Results

Use generated CSV, JSON, and charts. Record TTFT, tokens/s, generation and
end-to-end latency, peak RSS, peak managed memory, device memory, hit rate,
evictions, logical bytes read, scheduling overhead, prefetch usefulness, and
I/O waiting. For quantized runs record reconstruction error, compression ratio,
and output-token differences. For KV runs export per-token growth at multiple
sequence lengths. Blank values mean unsupported/unavailable; do not replace
them with zero.

## Limitations

MemFlow byte counters measure logical file bytes passed through the storage
layer. They do not prove physical SSD reads or writes because the OS/filesystem
may satisfy requests from cache. Do not claim one policy is superior without
repeated evidence across workloads and budgets.
