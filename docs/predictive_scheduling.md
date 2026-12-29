# Predictive memory scheduling

`PredictiveScheduler` sits above the existing `ExecutionGraph`,
`MemoryManager`, and `Prefetcher`. It does not own a second cache or transfer
implementation.

At operation position `p`, it asks the graph for unique model-weight IDs used in
the next configurable lookahead window. For a tensor with logical size `B` and
observed storage throughput `R`, its load estimate is:

```text
estimated_load_seconds = B / R
```

When no storage throughput has been observed, the estimate is zero and the
executor falls back to reactive loading. Scheduled requests are passed to the
existing prefetcher, which performs deduplication, reservation, budget checks,
and background loading. A tensor is considered useful when it was not already
resident and is resident when the scheduled wait completes.

The scheduler records decisions, predicted deadlines, computation/I/O timeline
entries, prediction errors, missed deadlines, I/O wait, useful prefetches, and
scheduling overhead. It can evict model weights whose graph lifetime has ended
when they are unpinned; reactive budget enforcement remains responsible for
eviction under memory pressure.

Use `lookahead=0` or disabled prefetching for the reactive fallback. Plans are
exported with `executor.export_schedule("schedule.json")`. The execution graph
itself remains exportable with `export_execution_plan(...)`.

This is a conservative sequential scheduler. It does not model dynamic control
flow, branches, loops, activation memory, physical SSD cache state, or an LLM
KV cache. Load estimates are based on observed aggregate storage throughput and
can be inaccurate when I/O contention or OS caching changes.
