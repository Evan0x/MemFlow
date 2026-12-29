# Performance analysis and optimization

## Evidence

The baseline benchmark used the tiny model, batch size 8, seed 1234, three
workloads (sequential, repeated, irregular), three budgets (8 KiB, 16 KiB,
64 KiB), two warm-ups, five repeats, and separate processes. The 81 baseline
and 81 after-change configurations completed without errors.

The dominant measured cost was managed execution itself: standard PyTorch was
about 0.008–0.009 ms per inference, while MemFlow was about 0.29–0.35 ms.
This small workload is dominated by storage, manager, and Python scheduling
overhead rather than matrix computation. Prefetching initially added about
0.93–1.17 ms of waiting because the executor scheduled the next request only
after the current layer had finished computing.

There was no observed cache thrashing or poor eviction decision in this
benchmark: the largest layer was 4,224 logical bytes, every selected budget
could hold it, and eviction count was zero for every run. Thus the policy
comparisons do not establish a winner. Bytes read were 289,528 for each
prefetch-enabled policy/configuration before and after the change.

## Change

`LayerExecutor` now schedules the next layer's parameter requests immediately
after the current layer's parameters are resident and before computation
starts. The existing reservation, deduplication, budget, pinning, and worker
shutdown logic remains unchanged. This is a scheduling correction, not a new
eviction or prefetch algorithm.

## Measured before/after

| Budget | Policy | Prefetch latency before (ms) | After (ms) | Change |
|---:|---|---:|---:|---:|
| 8 KiB | FIFO | 0.434 | 0.336 | -22.5% |
| 8 KiB | LRU | 0.423 | 0.326 | -23.0% |
| 8 KiB | LFU | 0.438 | 0.339 | -22.5% |
| 8 KiB | Adaptive | 0.449 | 0.342 | -23.9% |
| 16 KiB | FIFO | 0.420 | 0.381 | -9.4% |
| 16 KiB | LRU | 0.410 | 0.371 | -9.7% |
| 16 KiB | LFU | 0.413 | 0.360 | -12.9% |
| 16 KiB | Adaptive | 0.400 | 0.385 | -3.7% |
| 64 KiB | FIFO | 0.423 | 0.381 | -9.8% |
| 64 KiB | LRU | 0.400 | 0.366 | -8.6% |
| 64 KiB | LFU | 0.409 | 0.365 | -10.7% |
| 64 KiB | Adaptive | 0.411 | 0.352 | -14.3% |

After the change, prefetch wait averaged approximately 0.007–0.120 ms instead
of 0.930–1.171 ms. The 8 KiB Adaptive configuration was still slower than LRU
and FIFO after the change (0.342 ms versus 0.326 ms and 0.336 ms). At 16 KiB,
Adaptive was slower than LFU and LRU with prefetching; at 64 KiB it was the
fastest adaptive-policy run but still not universally best. These differences
are small, workload-specific, and not evidence of policy superiority.

## Trade-offs and remaining limitations

Scheduling earlier improves overlap when there is enough reserved capacity and
computation to hide I/O. With very small layers, worker scheduling overhead can
still dominate. The change does not reduce logical bytes transferred, does not
prove physical SSD activity, and cannot create overlap when the budget cannot
reserve the next tensor. Larger models and budgets that force actual evictions
are required to evaluate thrashing, eviction quality, and AdaptivePolicy
meaningfully.
