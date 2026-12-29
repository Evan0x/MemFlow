# Execution graph and tensor lifetime analysis

MemFlow represents supported execution as an ordered directed acyclic graph.
Each `OperationNode` records an operation kind, input tensor IDs, output tensor
IDs, and its execution position. Tensor IDs can occur in multiple operations,
which represents shared weights, residual inputs, or repeated accesses.

`ExecutionGraph.finalize()` collects every use position and emits a
`TensorLifetime`:

```text
interval(tensor) = [first_use(tensor), last_use(tensor)]
```

The graph distinguishes reusable model weights from temporary activations.
Weights remain eligible for manager eviction but are not classified as
activation-release candidates; activations can safely leave a resident cache
after their last use. Current executors keep activations as local computation
values rather than registering them in the parameter cache, so the lifetime
metadata is analysis/planning information and does not change activation
ownership.

`upcoming_requirements(position, depth)` returns unique model-weight IDs used by
the next operations. `LayerExecutor` uses it for prefetch scheduling, and
`GPT2Adapter` builds nodes for token/position embeddings, embedding addition,
Transformer blocks, final normalization, and the tied language-model head.
Repeated use of the tied GPT-2 embedding/LM-head ID is represented by multiple
graph uses rather than a duplicate weight.

AdaptivePolicy receives the lifetime table and current execution position. Its
urgency term uses the distance to first use when lifetime data is available;
FIFO, LRU, and LFU remain unchanged baselines. Plans can be exported with:

```python
executor.export_execution_plan("execution-plan.json")
```

The resulting JSON contains operation nodes and tensor lifetime records. The
analysis assumes a known sequential execution order and does not model dynamic
branches, loops, or activation memory outside MemFlow's managed parameter
cache.
