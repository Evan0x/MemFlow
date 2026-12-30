# KV-cache memory management

`KVCacheManager` maps each sequence and Transformer layer to an ordered table
of physical KV block IDs. `KVBlockPool` owns reusable fixed-capacity slots
and reference counts. Appending fills a partial tail before allocating a new
slot. A freed slot can be reused even when its physical ID is not adjacent to
the preceding block. `block_table(layer)` exposes logical order, physical IDs,
token ranges, residency, and reference counts.

`fork()` creates a second sequence table that shares the existing physical
blocks. Writes to a shared partial tail use copy-on-write. Blocks remain
available on disk after offloading; neither memory pressure nor reuse deletes
required attention history. `clear()` decrements references and deletes disk
copies only when the final owner releases a block. Shared blocks are opt-in
through `fork()`; identical prompts are not detected automatically.

GPT-2 uses full-context inference by default. Enable incremental KV reuse:

```bash
memflow infer "MemFlow is" --kv-cache --kv-block-size 16 \
  --kv-budget-bytes 67108864 --max-new-tokens 32
```

With KV reuse, the prompt is processed once. Each later decode step uses its
sequence's ordered history and appends the new key/value token. The continuous
batching adapter reads each row's block table through `get()`, pads different
history lengths, and masks padded positions. Current GPT-2 attention uses
ordinary PyTorch matrix multiplication. `get()` first copies paged CPU blocks
into contiguous key/value tensors; MPS execution then transfers those tensors.
This is a paged allocator, **not** a vLLM PagedAttention kernel.

Resident physical block capacity, including reusable free buffers, shares
the managed budget with model weights and prefetch reservations. Pool pressure
offloads whole blocks to `TensorStorage` safetensors files. Cache entries are
written when offloaded; a resident dirty block is held in memory until then.
Contiguous retrieval and attention assembly buffers are reported as temporary
allocations outside the managed cache budget. They can increase process RSS
or MPS allocator usage. See [paged_kv_allocator.md](paged_kv_allocator.md) for
accounting and limitations.
