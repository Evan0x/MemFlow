# MemFlow architecture

MemFlow has four deliberately small layers:

1. `TensorStorage` writes one tensor per safetensors file and maintains a JSON index containing shape, dtype, device, sizes, and creation time.
2. `MemoryManager` tracks registered tensors, enforces a logical-byte budget, and drops tensor references when offloading.
3. `EvictionPolicy` implementations select eligible unpinned victims. The adaptive policy is storage-independent and receives observed reload costs.
4. `LayerExecutor` and `GPT2Adapter` materialize only parameters needed for the current operation. `Prefetcher` optionally loads upcoming sequential parameters.

The managed budget is separate from process RSS. Activations, temporary workspace, tokenizer memory, and Python/PyTorch runtime allocations are not managed by the cache.
