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

This source release does not include measured results. Run the benchmark on target hardware and attach `results.csv`, `results.json`, and generated charts to a report. No performance superiority claim is made without those results.

## Limitations

Logical bytes read by `TensorStorage` are not physical SSD reads; filesystem and OS caches can satisfy them. The GPT-2 path recomputes context instead of using a KV cache, and cache budgets exclude activations and runtime overhead. Results are CPU- and workload-dependent. The adaptive urgency heuristic assumes configured sequential order is representative and does not model branches or loops.
