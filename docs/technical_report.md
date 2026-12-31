# MemFlow technical report

## Scope

Version 0.1.0 evaluates a disk-backed CPU tensor cache and a GPT-2-specific managed execution path. It is an engineering release, not a claim that the adaptive policy is optimal.

## Adaptive policy

```text
priority = (alpha * frequency + beta * reload_cost + gamma * urgency)
           / (normalized_size + epsilon) ** delta
```

Frequency is normalized access count, reload cost is an exponential moving average of observed load duration, urgency comes from known sequential order, and size is logical tensor bytes normalized within the registry. The lowest priority is evicted. Pinned tensors are excluded.

## Experimental methodology

`memflow benchmark` uses fixed seeds, identical generated models and inputs, warm-up iterations, repeated measurements, and one spawned process per configuration. It compares standard PyTorch with FIFO, LRU, LFU, and Adaptive Policy, with prefetching disabled and enabled where applicable. It exports latency, cold latency, RSS, managed memory, cache counters, storage-layer byte counters, and prefetch waiting metrics.

## Results

The local run used an Apple Silicon `arm64` Mac (`Mac16,12`), 10 logical CPUs,
16 GB RAM, macOS 27.3.1, Python 3.13.12, and PyTorch 2.16.0. It used the tiny
model, batch size 8, seed 1234, three workloads, budgets of 8/16/64 KiB, two
warm-ups, five repeats, and one spawned process per configuration. All 81
configurations completed without errors.

The largest layer was 4,224 logical bytes, so every selected budget held one
layer and eviction count was zero. Standard PyTorch measured approximately
0.009 ms per inference. MemFlow no-prefetch runs were approximately 0.29–0.35
ms; prefetch-enabled runs after scheduling optimization were approximately
0.33–0.45 ms. The optimization reduced prefetch-enabled latency by
approximately 9–24% versus the prior scheduling order and reduced measured
prefetch waiting from roughly 0.93–1.17 ms to approximately 0.007–0.12 ms.
Logical bytes read did not decrease, and these results do not establish policy
superiority or meaningful eviction-policy rankings.

Measured CSV, JSON, and PNG artifacts are generated locally under
`benchmark-results/` and `benchmark-results-after/`; those directories are
intentionally excluded from Git. Rerun `memflow benchmark` to reproduce results
on another machine.

## Limitations

Logical bytes read by `TensorStorage` are not physical SSD reads; filesystem and OS caches can satisfy them. GPT-2 recomputes context by default; optional block-based KV reuse was not part of these measurements. Cache budgets exclude activations and runtime overhead. Results are CPU- and workload-dependent. The adaptive urgency heuristic assumes configured sequential order is representative and does not model branches or loops.

## v0.2.0 performance evaluation

### Experimental setup

The release benchmark command extended `memflow/benchmark.py`. It ran 23 isolated
configurations with one warm-up and three measured repeats per configuration.
Standard Transformers, the v0.1.0 tagged `GPT2Adapter`, and the v0.2.0
`MemFlowEngine` used one identical synthetic checkpoint generated from seed
1234, input IDs `[1..8]`, and greedy decoding. The checkpoint was a randomly
initialized GPT-2-shaped model with two blocks, width 32, vocabulary 64, and
context 128. Thus token agreement is a consistency check, not language quality.
The v0.1.0 code came from tag commit
`9a15691bcfd3e99f8cb93b87892010d3daeb5f44`. Runs used separate spawned
processes (the historical adapter used a separate Python subprocess). Current
environment: macOS 27.3.1, arm64 Apple Silicon, 10 logical CPUs, 16 GiB unified
memory, Python 3.13.12, PyTorch 2.16.0. MPS availability was true. The local
v0.2 working tree contained changes at measurement time; the JSON records the
base commit and dirty state.

The suite measured model initialization separately and includes it in
`end_to_end_latency_seconds`. `latency_seconds`, TTFT, and token throughput
refer to generation. RSS was sampled at 1 ms; managed allocations at the same
sampling cadence; MPS memory counters were sampled at 10 ms and at run end.
Repeated-run mean and population standard deviation are recorded. Tensor
reconstruction error is mean absolute tensor error. Output difference is the
count and fraction of generated token IDs differing from the matched standard
PyTorch run. The benchmark does not compare logits or a language-quality
dataset. KV traces are sampled at each generated token.

### Matched results

The matched CPU sequence used a 256 KiB cache budget, FIFO, FP32, no KV, and
no predictive scheduling. Values are means from three measured runs:

| Implementation | Generation latency | TTFT | Tokens/s | End-to-end latency | Peak RSS | Peak managed |
|---|---:|---:|---:|---:|---:|---:|
| Standard Transformers | 1.86 ms | 0.23 ms | 4,908 | 998.5 ms | 355.2 MB | n/a |
| v0.1.0 tagged adapter | 13.25 ms | 1.62 ms | 690 | 498.7 ms | 254.2 MB | 49.6 KiB |
| v0.2.0 engine | 14.34 ms | 1.77 ms | 559 | 531.1 ms | 258.9 MB | 49.6 KiB |

The v0.2 matched run was about 8.2% slower in generation latency than v0.1 on
this workload. Both had zero generated-token mismatches against the standard
run. Standard in-memory Transformers was faster and used more RSS in this
small experiment; this is not evidence about larger models or other hardware.

### Scheduling, budget and KV ablations

| Ablation | Mean generation latency | Relevant measured behavior |
|---|---:|---|
| Reactive | 14.61 ms | v0.2 scheduling baseline |
| Predictive, no prefetch | 14.89 ms | 0.253 ms scheduler overhead |
| Predictive + prefetch | 15.70 ms | 0.515 ms scheduler overhead, 0.082 ms waiting, 6.45% hit rate |
| Fixed budget | 14.26 ms | capacity remained 256 KiB |
| Adaptive budget | 15.20 ms | capacity remained 256 KiB; available memory was about 24%, in hysteresis |
| KV off | 14.14 ms | 8 generated tokens |
| KV on | 36.89 ms | 7.5 KiB KV state at sequence length 16 |

The scheduler/prefetch path regressed on the tiny model. Adaptive control made
no capacity change, so this run cannot establish an effect from actual budget
adjustments. The block KV implementation added overhead for these short
sequences.

### Quantization and profiles

| Storage | Mean generation latency | Peak managed weight bytes | Compression ratio | Mean reconstruction error | Token mismatches |
|---|---:|---:|---:|---:|---:|
| FP32 | 14.32 ms | 49.6 KiB | 0.98x | 0 | 0 |
| FP16 | 15.10 ms | 24.8 KiB | 1.94x | 8.04e-7 | 0 |
| INT8 | 14.47 ms | 12.5 KiB | 3.15x | 3.03e-5 | 0 |

Smaller stored weights reduced managed weight bytes, but neither precision
improved latency. Token agreement covers only this random tiny model.

The shipped profiles measured 15.36 ms (Balanced, 256 MiB capacity), 37.55 ms
(Memory-saving, 128 MiB capacity, INT8, KV and dynamic controller enabled),
and 38.32 ms (Low-latency, 512 MiB, prefetch and KV enabled). These profiles
change multiple settings together and are not isolated causal comparisons.

### Device and KV results

On MPS, v0.2 measured 67.48 ms generation latency, 8.68 ms TTFT, and 119.6
tokens/s; the matched v0.2 CPU run measured 14.61 ms, 1.69 ms, and 543.7
tokens/s. Standard Transformers measured 10.63 ms on MPS. Sampled v0.2 peak
RSS was 470.5 MB on MPS and 258.8 MB on CPU. MPS peak allocator bytes were
about 82 KiB with about 9.16 MB driver allocation. MPS did not accelerate this
small workload. CPU has no separate device-memory counter; MPS counters
overlap Apple Silicon unified memory.

KV logical size grew from 7.5 KiB at sequence length 16 to 15.5 KiB at 32 and
31.5 KiB at 64. Per-token logical, resident, and offloaded samples are in the
JSON/CSV output. The full 23-row dataset and charts are under
`benchmark-results/budget-v0.2.0-release/`, excluded from Git.

### Unsuccessful optimizations and limitations

- Predictive scheduling and background prefetch increased latency on this
  tiny CPU workload; the hit rate was low and scheduling time was nonzero.
- Adaptive budget control stayed in its hysteresis band. This is not a
  controller stress evaluation.
- FP16 and INT8 lowered managed storage bytes but did not lower latency.
- KV blocks increased latency on short requests because storage and attention
  reconstruction overhead exceeded avoided full-context work.
- MPS was substantially slower than CPU here. No acceleration claim follows.
- The model is tiny and randomly initialized, contexts are short, and there
  are three repeats. Results do not generalize to pretrained GPT-2 or larger
  workloads. RSS sampling can miss brief peaks.
- `logical_bytes_read` is an application storage counter, not physical drive
  traffic; OS cache effects remain unknown.

## v0.3.0 serving workload evaluation

The Phase 34 load runner uses the production local request manager, isolated
sessions, continuous batching engine, model registry/manager, and global memory
coordinator. It measures the available pretrained GPT-2 checkpoint and a small
random-weight two-layer GPT-2 fixture. Use the exact five-repeat results in
[benchmark_report.md](benchmark_report.md) and `benchmark-results-serving/`;
that report documents the local hardware, model hashes, workload matrix,
aggregate statistics, CSV/JSON outputs, and charts.

The benchmark exercises sequential, static, and continuous modes, identical
prefix-cache on/off workloads, and FIFO/adaptive request policies. A two-model
switch case records cold loads, warm switching, per-model memory, and global
quotas. Manual lifecycle work observed prefix block reference sharing while a
request was active, reference release after cancellation, and zero active KV
blocks after clearing the retained prefix. Greedy output matches the local
Transformers reference and repeated same-seed model output matches exactly.

The tiny random-weight fixture validates architecture, routing, and memory
coordination only; it is not an output-quality model. The paged allocator has no
non-paged comparison, v0.2.0 has no request manager or batching engine, and no
matched external serving system was available. These local CPU results are not
a production inference performance claim.

Five-repetition mean tokens/s at concurrency 1/2/4/8/16 were 20.92/33.34/
53.74/74.59/77.91, with respective standard deviations 0.57/1.72/3.14/5.88/
2.14. At concurrency 4 on the matched unique-prompt workload, sequential,
static, continuous FIFO, and continuous adaptive measured 19.24/51.26/47.74/
48.20 tokens/s. Prefix caching on/off measured 53.74/40.65 tokens/s on the
identical repeated-prefix workload. Cold second-model switching averaged
116.8 ms and warm switching back 101.8 ms. Full P50/P95/P99 and mean/median/
standard-deviation measurements are in the generated summary CSV and JSON.
