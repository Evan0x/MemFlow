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
