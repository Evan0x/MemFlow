# Adaptive cost-aware policy

`AdaptivePolicy` is an experimental eviction policy that keeps the existing
FIFO, LRU, and LFU policies available as baselines. For an eligible tensor it
computes:

```text
priority = (alpha * frequency + beta * reload_cost + gamma * urgency)
           / (normalized_size + epsilon) ** delta
```

The policy evicts the lowest priority. Frequency is access count normalized by
the largest count in the registry. Reload cost is an exponentially smoothed
measurement of observed disk reload time. Urgency is a conservative signal from
the configured sequential execution order: tensors earlier in that order are
treated as more urgent. Size is logical tensor bytes normalized by the largest
registered tensor. `alpha`, `beta`, `gamma`, `delta`, and `epsilon` are
configurable on the policy object.

The policy records each decision in `decisions` and exposes its rolling reload
costs in `reload_costs` for later analysis. Pinned tensors are never candidates.
It is intentionally a simple heuristic: it does not model branching execution,
future loops, activation memory, or changing storage devices. The urgency signal
also assumes the supplied execution order remains representative.

Prefetch depth is adjusted conservatively: when I/O is slower than computation
and memory is available it can grow up to the configured depth; when overlap is
already good or memory slack is low it shrinks. This does not claim adaptive
prefetching or eviction is superior. Benchmark results are required before
making that claim.
