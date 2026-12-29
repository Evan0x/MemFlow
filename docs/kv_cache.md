# KV-cache memory management

`KVCacheManager` stores per-layer key/value tensors in fixed-size sequence
blocks. Every block is persisted through `TensorStorage`; its key/value tensors
may also remain resident in a bounded RAM working set. When RAM is constrained,
blocks are offloaded, never discarded, so required attention history remains
available. `get(layer, start, end)` restores blocks in sequence order and
returns concatenated key/value tensors for attention.

GPT-2 uses full-context inference by default. Enable incremental KV reuse
explicitly with:

```bash
memflow infer "MemFlow is" --kv-cache --kv-block-size 16 \
  --kv-budget-bytes 67108864 --max-new-tokens 32
```

With the cache enabled, the prompt is processed once and each generated token
uses the existing history plus its new key/value pair. The cache tracks logical
bytes, resident RAM bytes, offloaded bytes, retrieval count, retrieval latency,
and bytes loaded. Its RAM budget is coordinated with model-weight managed bytes
and in-flight prefetch reservations when a `MemoryManager` is supplied.

The `fifo`/`lru` cache policy controls which resident blocks are offloaded; it
never deletes required history. `clear()` explicitly deletes persisted blocks
for the active sequence.

This is block-based storage, not a true PagedAttention kernel. It concatenates
retrieved blocks for ordinary PyTorch attention and therefore has copying and
Python overhead. It is CPU-compatible, does not require CUDA, and does not yet
provide page-table scheduling, attention-kernel paging, multi-sequence sharing,
or eviction of history that remains semantically required.
