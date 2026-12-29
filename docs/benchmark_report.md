# MemFlow benchmark report

## Environment

- Date/commit:
- Hardware/CPU:
- Operating system:
- Python:
- PyTorch:
- Model size and batch size:
- Memory budget:
- Warmups/repeats/seed:

## Method

Describe the identical model and inputs, cold/warm-cache setup, workload
(sequential, repeated, or irregular), and process isolation used.

## Results

Use the generated `results.csv`, `results.json`, and charts. Record latency,
TTFT, tokens/s, peak RSS, peak managed memory, hit rate, evictions, bytes read,
prefetch hit rate, and I/O waiting time. Blank token metrics mean the workload
was not autoregressive.

## Limitations

MemFlow byte counters measure logical file bytes passed through the storage
layer. They do not prove physical SSD reads or writes because the OS/filesystem
may satisfy requests from cache. Do not claim one policy is superior without
repeated evidence across workloads and budgets.
