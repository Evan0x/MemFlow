# Paged KV allocator and accounting

## Layout and lifetime

Every `KVCacheBlock` has capacity `B` tokens and stores one key and one value
buffer of shape `[1, heads, B, head_dim]` on CPU while resident. The block pool
assigns a stable physical ID and maintains free-ID queues by block shape and
dtype. Per-sequence,
per-layer tables hold physical IDs in logical token order. Reusing an ID does
not change the order of any active table. A shared block has a reference count
above one. `fork()` retains table references, and an append to a shared partial
tail copies it into a new slot before writing. A full shared block needs no
copy because the next token starts a new block.

On offload, the pool writes only the used token prefix to `TensorStorage` as
two safetensors tensors. Reload allocates a fixed-capacity CPU slot and copies
the prefix back. Released blocks drop their disk copies after the last
reference disappears. Free resident buffers can be reused; they still count
against the managed budget and are reclaimed first under pressure. Failed
cleanup attempts continue releasing other blocks and report an error.

## Mathematical accounting

For active physical block `i`, let `Hᵢ` be heads, `Dᵢ` head dimension,
`eᵢ` bytes per element, and `tᵢ` used tokens. Then:

```text
capacity_i = 2 × H_i × B × D_i × e_i
useful_i   = 2 × H_i × t_i × D_i × e_i
resident_KV = sum(capacity_i for resident physical blocks, including free buffers)
fragmentation = sum(capacity_i - useful_i for resident active blocks)
block_utilization = sum(t_i for active unique blocks) / (B × active_block_count)
managed_committed = resident_weights + resident_KV + prefetch_reservations
```

`logical_bytes` is summed across sequence tables and therefore counts a
shared prefix once per referencing sequence. Physical resident bytes count
each block once. `offloaded_bytes` counts useful token bytes for offloaded
table entries; it is not `logical_bytes - resident_KV` because partial slots
and free buffers make those quantities incomparable. `free_resident_bytes`
reports retained reusable buffers separately.

`get(layer, start, end)` copies ordered blocks into contiguous CPU tensors.
The allocator tracks live and peak output bytes across sessions with tensor
lifetime hooks. It also tracks total copied bytes and retrieval duration.
The GPT-2 adapter records
the size and duration of its assembled attention K/V tensors. These temporary
allocations are **additional** to `managed_committed`; they are not reserved
against the tensor-cache budget. Adapter assembly counters cover final
assembled K/V tensors, so intermediate padding, transfer, attention-score,
and runtime allocations may add further memory. On Apple Silicon, CPU and
MPS allocations use unified physical memory; these figures must not be
summed as independent pools. Process RSS and MPS allocator counters remain
separate observations.

## Telemetry and limits

`GET /api/metrics`, `/api/memory`, and `/ws/metrics` expose pool occupancy,
free and shared blocks, reuse, copy-on-write, allocation and offload counts,
allocation overhead, resident and peak bytes, utilization, fragmentation,
and contiguous materialization metrics. `GET /api/engine` includes the pool
snapshot. `KVCacheManager.block_table()` exposes mappings for Python callers.
Storage byte counters describe logical file I/O, not physical SSD traffic.

The attention implementation requires contiguous K/V reconstruction and does
not address blocks directly in its matrix multiplication. Copies can erase
the memory or speed benefit of paging, especially for long histories or MPS
transfers. Copy-on-write may require two resident slots temporarily and can
raise `MemoryError` when the shared budget cannot fit them. Pool state and
resident dirty blocks are process-local; a restart does not resume an active
sequence. The allocator does not guarantee avoidance of operating-system
out-of-memory events.
