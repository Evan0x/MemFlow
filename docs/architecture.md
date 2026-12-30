# MemFlow architecture

MemFlow keeps its execution components separate and adds a single-session
`MemFlowEngine` orchestration layer for GPT-2. The engine validates a profile,
owns model and worker lifetimes, and exposes shared accounting and structured
metrics to the CLI and FastAPI. The underlying components remain reusable:

1. `TensorStorage` writes one tensor per safetensors file and maintains a JSON index containing shape, dtype, device, sizes, and creation time.
2. `MemoryManager` tracks registered tensors, enforces a logical-byte budget, and drops tensor references when offloading.
3. `EvictionPolicy` implementations select eligible unpinned victims. The adaptive policy is storage-independent and receives observed reload costs.
4. `LayerExecutor` and `GPT2Adapter` materialize only parameters needed for the current operation. `Prefetcher` optionally loads upcoming sequential parameters.
5. `DeviceBackend` selects CPU (default) or available Apple MPS, transfers managed tensors, synchronizes measured work, and reports available MPS allocator counters.

For engine-managed GPT-2 generation, resident weights, resident KV blocks, and
in-flight transfer reservations share one logical managed capacity. The budget
is separate from process RSS. Activations, temporary workspace, tokenizer
memory, and Python/PyTorch runtime allocations are not managed by this
capacity. On Apple Silicon, CPU and MPS use the same physical unified memory;
see [device_backend.md](device_backend.md) and [unified_engine.md](unified_engine.md).
