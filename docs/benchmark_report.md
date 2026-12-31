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

## Phase 34 serving workload (v0.3.0)

### Environment and method

Measured on 2026-12-30 with the local `models/gpt2` checkpoint (SHA-256 is
recorded in `benchmark-results-serving/results.json`), CPU backend, Apple
Silicon arm64, 10 logical CPUs, 16 GiB RAM, macOS 27.3.1, Python 3.13.12,
PyTorch 2.12.0, Transformers 5.12.1. The configured managed budget was 1 GiB;
the paged KV pool budget was 64 MiB and block size was 16 tokens. The local
checkpoint is the only registered checkpoint available in this checkout.

The run used seed 1234, 16 requests per repeat, two warm-ups and two measured
repeats per case. The main sweep used 32-token prompts, two generated tokens,
fixed burst admission, FIFO scheduling, repeated prompts, KV caching and prefix
caching enabled. Additional cases compared sequential/static/continuous modes,
FIFO/shortest-job, prefix caching on/off, a 2 requests/second arrival stream,
and 64-token unique prompts with four generated tokens. Percentiles are computed
from the 16 completed requests within each repeat and then averaged across the
two repeat-level result rows. CSV and JSON retain both repeat rows rather than
only the averages. RSS is a sampled process peak; managed bytes are MemFlow's
logical accounting and are not added to RSS.

### Measured findings

| Fixed concurrency | Mean aggregate tokens/s | Mean requests/s | Mean P50 E2E | Mean P95 E2E | Mean P99 E2E | Mean P50 TTFT | Mean inter-token latency | Mean queue wait |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.0 | 10.0 | 897 ms | 1,506 ms | 1,604 ms | 51 ms | 47 ms | 749 ms |
| 2 | 34.7 | 17.4 | 580 ms | 920 ms | 920 ms | 60 ms | 53 ms | 407 ms |
| 4 | 56.5 | 28.3 | 426 ms | 564 ms | 564 ms | 79 ms | 60 ms | 216 ms |
| 8 | 82.0 | 41.0 | 388 ms | 388 ms | 388 ms | 122 ms | 77 ms | 104 ms |
| 16 | 79.4 | 39.7 | 340 ms | 341 ms | 402 ms | 199 ms | 141 ms | 1 ms |

These are one machine/checkpoint and two repeats. Throughput increased through
concurrency 8, then was slightly lower at 16 while P50 latency continued to
fall under this fixed 16-request burst. This is a small bounded sample, not a
saturation curve or a general throughput claim. Across all cases the maximum
sampled process RSS was about 819 MiB and peak managed accounting was about
147 MiB. Prefix-enabled repeated-prefix rows reported 480 reused tokens across
the two repeats (about 46.9% of 1,024 prompt tokens); their KV pool utilization
was 1.0 and measured internal fragmentation was 0 bytes. Rows without active
KV/prefix allocations report utilization unavailable rather than zero.

At concurrency 4 on the unique 32-token workload, continuous/FIFO measured
52.5 tokens/s, static/FIFO 52.5 tokens/s, and sequential/FIFO 19.8 tokens/s.
The repeated-prefix sweep and this unique-prefix mode comparison are different
workloads, and each has only two repeats. The shortest-job unique case measured
46.7 tokens/s versus 52.5 tokens/s for FIFO, while the prefix-off repeated case
measured 52.5 tokens/s versus 56.5 tokens/s with prefix caching enabled. These
measurements do not establish a universally better policy or prefix-cache
speedup. The controlled-arrival case achieved
2.1 requests/s at a configured 2 requests/s. All 22 recorded repeat rows had
zero failed requests and zero resource-exhaustion events; no workload request
was cancelled during the benchmark.

Greedy generation was checked against `transformers.GPT2LMHeadModel` using the
same local checkpoint, prompt token IDs, FP32 CPU execution, and generation
length. The two generated token IDs matched exactly. A separate targeted manual
request-lifecycle check admitted two distinct sessions, cancelled one after its
first token, and let the other finish. It observed distinct session IDs and
token buffers, terminal states Cancelled/Completed, zero remaining engine
sessions, zero active KV blocks, and zero in-flight reservations.

### Comparisons not made

- `v0.2.0` has no `RequestManager` or `ContinuousBatchingEngine`, so an
  equivalent concurrent serving comparison is not reproducible from that tag.
- The current supported KV implementation is paged; there is no separate
  contiguous allocator implementation to compare against.
- Only one local GPT-2 checkpoint was available, so no multi-model workload was
  measured. Different architectures are not interchangeable in weights or KV.
- No external serving engine was measured because hardware, server, model, and
  experimental conditions were not matched.
- CPU only was measured. This report does not compare MPS, CUDA, or production
  inference engines.

The result files and charts are `benchmark-results-serving/results.json`,
`results.csv`, `throughput_vs_concurrency.png`, and
`latency_vs_throughput.png`. To reproduce the recorded workload, run the exact
command in the README's “Local serving load benchmark” section. The generated
artifact records environment versions, settings, checkpoint hash, failure and
cancellation counts, and each repeat. The current source tree is marked dirty
because the benchmark implementation is part of this release work.
