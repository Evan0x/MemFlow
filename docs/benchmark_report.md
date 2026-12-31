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

Measured on 2026-12-30 on Apple Silicon arm64 with 10 logical CPUs and 16 GiB
RAM, macOS 27.3.1, Python 3.13.12, PyTorch 2.12.0, and Transformers 5.12.1.
The CPU run used the local pretrained `models/gpt2` checkpoint and a local
random-weight GPT-2 fixture with two layers, 64 hidden units, two heads, and a
128-token context. Both checkpoint hashes and registry entries are recorded in
the JSON. Managed quota was 1 GiB, KV quota 64 MiB, and block size was 16 tokens.

Each feasible serving case ran two warm-ups and five measured repeats. Each
request workload had 16 requests. The concurrency sweep used 32-token repeated
prefixes and two generated tokens at levels 1, 2, 4, 8, and 16. Mode and policy
ablations use 32-token unique prefixes, two generated tokens, and concurrency 4.
The cache pair uses identical repeated prompts with cache on/off. A rate case
arrived at 2 requests/second. A long-prefix case used 64-token unique prompts
and four generated tokens. Multi-model switching ran five separate cold-start
manager cycles, each with two warm-up requests per model before measurement.

The `results` rows retain per-repeat latency samples and counters. `summaries`
and `results_summary.csv` report means, medians, sample standard deviations,
and request-level P50/P95/P99 values across the five repeats. RSS is sampled
process memory; managed bytes are MemFlow accounting and are reported
separately. Neither should be added to the other.

### Throughput sweep

| Concurrency | Tokens/s mean ± SD | Tokens/s median | Requests/s mean ± SD | E2E P50 | E2E P95 | E2E P99 | TTFT mean | Inter-token mean | Queue wait mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.92 ± 0.57 | 21.07 | 10.46 ± 0.28 | 842 ms | 1,500 ms | 1,523 ms | 50 ms | 46 ms | 710 ms |
| 2 | 33.34 ± 1.72 | 34.16 | 16.67 ± 0.86 | 570 ms | 935 ms | 1,050 ms | 65 ms | 55 ms | 424 ms |
| 4 | 53.74 ± 3.14 | 54.61 | 26.87 ± 1.57 | 371 ms | 607 ms | 653 ms | 81 ms | 61 ms | 234 ms |
| 8 | 74.59 ± 5.88 | 73.70 | 37.29 ± 2.94 | 398 ms | 484 ms | 484 ms | 124 ms | 88 ms | 114 ms |
| 16 | 77.91 ± 2.14 | 78.52 | 38.96 ± 1.07 | 344 ms | 400 ms | 407 ms | 203 ms | 142 ms | 1 ms |

Every configured concurrency level was achieved in all five repeats. The main
sweep's measured throughput varied by case; the 16-request burst does not
establish a saturation point. Across single-model cases, maximum sampled RSS
was 864 MiB, peak managed weight residency was 147.2 MiB, and peak combined
managed weights plus KV residency was 200.1 MiB.
With prefix caching enabled, the concurrency-4 repeated case reused 1,008 of
2,560 prompt tokens (39.4%); recorded pool utilization was 1.0 and internal
fragmentation was 0 bytes. Cache-disabled rows report no prefix reuse.

### Matched ablations and model switching

| Matched workload | Mean tokens/s | Median tokens/s | SD tokens/s | E2E P50 / P95 / P99 |
|---|---:|---:|---:|---:|
| Sequential, unique prompt | 19.24 | 19.73 | 1.29 | 896 / 1,619 / 1,776 ms |
| Static, unique prompt | 51.26 | 54.15 | 5.45 | 390 / 615 / 766 ms |
| Continuous FIFO, unique prompt | 47.74 | 46.42 | 3.12 | 470 / 694 / 721 ms |
| Continuous adaptive, unique prompt | 48.20 | 48.85 | 2.75 | 477 / 683 / 722 ms |
| Continuous FIFO, repeated prefix, cache on | 53.74 | 54.61 | 3.14 | 371 / 607 / 653 ms |
| Continuous FIFO, repeated prefix, cache off | 40.65 | 41.68 | 9.53 | 539 / 951 / 1,158 ms |

The cache-off case showed high run-to-run variability (SD 9.53 tokens/s). These
results show this workload's measured values only; they do not establish that
one mode or policy is generally better. The controlled-arrival case
achieved 2.09 requests/s at 2 requests/s. The 64-token prompt/four-token output
case measured 43.64 tokens/s (SD 3.07). Across 60 single-model repeat rows,
there were zero failed/cancelled requests and zero resource-exhaustion events.

The multi-model case routed `local:gpt2`, `local:gpt2-tiny`, then
`local:gpt2` again. Across five repetitions, first-model request latency was
1.278 s mean (SD 0.296), cold second-model switch latency was 116.8 ms mean
(SD 2.5), and warm switch-back latency was 101.8 ms mean (SD 9.5). Cold-switch P50/P95/P99
was 117.5/119.3/119.3 ms; warm-switch P50/P95/P99 was 100.6/115.9/115.9 ms.
The model manager reported mean model-load times of 0.399 s for full GPT-2
and 0.086 s for the tiny checkpoint. The coordinator allocated 1 GiB of quota,
split 512 MiB per model; actual measured managed use after requests was about
1.14 MiB. Multi-model process RSS peaked around 1.25 GiB. These memory figures
are separate metrics and are not summed. Same-seed output matched across the
first and warm-return GPT-2 request in all five repetitions.

Greedy inference on the full GPT-2 checkpoint matched the local
`GPT2LMHeadModel` reference's exact token IDs. Manual state checks observed
distinct request sessions and output buffers. A prefix-cache reference-count
check observed 16 reused tokens and two shared blocks while active; cancellation
reduced shared blocks to zero, and clearing the retained prefix cache released
all active blocks and reservations.

### Unsupported comparisons and limitations

- The tiny checkpoint is randomly initialized and exists for GPT-2 adapter,
  routing, and memory-coordination checks. It is not a useful language model.
- The fixture generator and model files are local; `models/` is gitignored. To
  reproduce multi-model rows, run the README generator command first using the
  already available local GPT-2 tokenizer.
- v0.2.0 contains no request manager or continuous batching engine, so no
  equivalent request-serving comparison is possible.
- MemFlow implements paged KV blocks only; no non-paged allocator exists for an
  allocator comparison. Different architectures cannot share model weights or
  KV blocks, and no third architecture is supported.
- No external engine was measured because no matched hardware, model, and
  workload setup was available. The data do not support production-engine
  superiority claims.
- This is one CPU machine and a short-token workload. The 16-request burst is
  bounded, and results do not generalize to longer generation, larger batches,
  MPS/CUDA, or other hardware.

Artifacts: `benchmark-results-serving/results.json`, `results.csv`,
`results_summary.csv`, `throughput_vs_concurrency.png`, and
`latency_vs_throughput.png`. Reproduce with the README's five-repeat command.
