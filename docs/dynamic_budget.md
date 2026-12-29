# Dynamic memory budgets

`MemoryPressureMonitor` samples `psutil.virtual_memory()` and the current
process RSS. These APIs work on macOS and expose available/total system memory
without requiring platform-specific dependencies. MemFlow also reports managed
tensor bytes and in-flight prefetch reservations separately from RSS.

`DynamicBudgetController` supports:

- `mode="fixed"`: records pressure but never changes the configured budget.
- `mode="adaptive"`: applies a 25% decrease below the low available-memory
  threshold or a 25% increase above the high threshold, bounded by minimum and
  maximum capacities.

Available-memory ratios are exponentially smoothed. Hysteresis uses separate
low/high thresholds, and a cooldown interval prevents rapid reversals. Budget
reductions call `MemoryManager.set_budget()`, which evicts only unpinned
resident tensors and preserves pinned tensors. Existing prefetch reservations
are included in capacity checks; the predictive scheduler cancels speculative
requests and reduces prefetch depth when a new budget leaves no slack.

Every update records the pressure sample, budget, and adjustment reason.
Export history with `controller.export_json("memory-budget.json")`.

The controller manages the tensor-cache capacity, not total process memory. It
cannot account for every Python/PyTorch allocation, activation, filesystem
cache, or external process, and it provides no guarantee against operating
system out-of-memory events. Thresholds and step sizes are intentionally simple
and should be validated for each workload.
