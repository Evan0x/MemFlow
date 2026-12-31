"""Reusable fixed-capacity physical KV blocks with disk backing."""

import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from threading import RLock
from typing import Optional

import torch


@dataclass
class KVCacheBlock:
    physical_id: int
    capacity_tokens: int
    heads: int
    head_dim: int
    dtype: torch.dtype
    used_tokens: int = 0
    ref_count: int = 1
    key: Optional[torch.Tensor] = None
    value: Optional[torch.Tensor] = None
    key_id: Optional[str] = None
    value_id: Optional[str] = None
    dirty: bool = False
    pin_count: int = 0
    last_access: float = 0.0
    assigned_at: float = 0.0
    element_bytes: int = field(init=False, repr=False)

    def __post_init__(self):
        self.element_bytes = torch.empty((), dtype=self.dtype).element_size()

    @property
    def capacity_bytes(self):
        return 2 * self.heads * self.capacity_tokens * self.head_dim * self.element_bytes

    @property
    def logical_bytes(self):
        return self.capacity_bytes * self.used_tokens // self.capacity_tokens

    @property
    def resident_bytes(self):
        return self.capacity_bytes if self.key is not None and self.value is not None else 0


class KVBlockPool:
    """Physical block owner; reference counts are shared across sequences."""

    def __init__(self, storage, block_size: int, memory_manager=None, lock=None):
        self.storage, self.block_size, self.memory_manager = storage, block_size, memory_manager
        self._lock = lock or RLock()
        self._blocks = {}
        self._free = {}
        self._next_id = 0
        self.allocation_count = 0
        self.reuse_count = 0
        self.copy_on_write_count = 0
        self.offload_count = 0
        self.allocation_seconds = 0.0
        self.buffer_allocation_count = 0
        self.buffer_allocation_seconds = 0.0
        self.peak_resident_bytes = 0
        self.materialization_live_bytes = 0
        self.materialization_peak_bytes = 0

    def materialization_added(self, size: int):
        with self._lock:
            self.materialization_live_bytes += size
            self.materialization_peak_bytes = max(self.materialization_peak_bytes,
                                                   self.materialization_live_bytes)

    def materialization_released(self, size: int):
        with self._lock:
            self.materialization_live_bytes -= size

    @property
    def resident_bytes(self):
        with self._lock:
            return sum(block.resident_bytes for block in self._blocks.values())

    def block(self, physical_id: int) -> KVCacheBlock:
        with self._lock:
            block = self._blocks.get(physical_id)
            if block is None or block.ref_count < 1:
                raise KeyError(f"unknown active KV block: {physical_id}")
            return block

    def allocate(self, heads: int, head_dim: int, dtype: torch.dtype) -> KVCacheBlock:
        started = time.perf_counter()
        with self._lock:
            free = self._free.get((heads, head_dim, dtype))
            block = self._blocks[free.popleft()] if free else None
            if block is not None:
                self.reuse_count += 1
            if block is None:
                block = KVCacheBlock(self._next_id, self.block_size, heads, head_dim, dtype)
                self._blocks[block.physical_id] = block
                self._next_id += 1
                self.allocation_count += 1
            block.used_tokens = 0
            block.ref_count = 1
            block.dirty = False
            block.assigned_at = block.last_access = time.monotonic()
            self.allocation_seconds += time.perf_counter() - started
            return block

    def retain(self, physical_id: int):
        with self._lock:
            self.block(physical_id).ref_count += 1

    def release(self, physical_id: int):
        with self._lock:
            block = self.block(physical_id)
            block.ref_count -= 1
            if block.ref_count:
                return
            errors = []
            for tensor_id in (block.key_id, block.value_id):
                if tensor_id is not None:
                    try:
                        self.storage.delete(tensor_id)
                    except Exception as exc:
                        errors.append(str(exc))
            block.key_id = block.value_id = None
            block.used_tokens = 0
            block.dirty = False
            self._free.setdefault((block.heads, block.head_dim, block.dtype), deque()).append(block.physical_id)
            if errors:
                raise RuntimeError("KV block cleanup failed: " + "; ".join(errors))

    def ensure_resident(self, block: KVCacheBlock):
        with self._lock:
            if block.key is not None:
                block.last_access = time.monotonic()
                return
            if self.memory_manager is not None:
                self.memory_manager.ensure_kv_allocation(block.capacity_bytes)
            shape = (1, block.heads, block.capacity_tokens, block.head_dim)
            allocated_at = time.perf_counter()
            key = torch.empty(shape, dtype=block.dtype)
            value = torch.empty(shape, dtype=block.dtype)
            self.buffer_allocation_count += 1
            self.buffer_allocation_seconds += time.perf_counter() - allocated_at
            if block.used_tokens:
                if block.key_id is None or block.value_id is None:
                    raise RuntimeError("KV block has no resident or disk-backed history")
                key[:, :, :block.used_tokens].copy_(self.storage.load(block.key_id).materialize())
                value[:, :, :block.used_tokens].copy_(self.storage.load(block.value_id).materialize())
            block.key, block.value = key, value
            block.last_access = time.monotonic()
            self.peak_resident_bytes = max(self.peak_resident_bytes, self.resident_bytes)

    def copy_on_write(self, physical_id: int) -> KVCacheBlock:
        with self._lock:
            source = self.block(physical_id)
            if source.ref_count == 1:
                return source
            source.pin_count += 1
            try:
                self.ensure_resident(source)
                target = self.allocate(source.heads, source.head_dim, source.dtype)
                try:
                    self.ensure_resident(target)
                    target.key[:, :, :source.used_tokens].copy_(source.key[:, :, :source.used_tokens])
                    target.value[:, :, :source.used_tokens].copy_(source.value[:, :, :source.used_tokens])
                    target.used_tokens = source.used_tokens
                    target.dirty = True
                except Exception:
                    self.release(target.physical_id)
                    raise
                source.ref_count -= 1
                self.copy_on_write_count += 1
                return target
            finally:
                source.pin_count -= 1

    def _offload(self, block: KVCacheBlock):
        if block.key is None or block.pin_count:
            return False
        if block.ref_count and block.used_tokens and (block.dirty or block.key_id is None):
            key_id = self.storage.save(block.key[:, :, :block.used_tokens].contiguous(), f"kv-{uuid.uuid4().hex}-k")
            try:
                value_id = self.storage.save(block.value[:, :, :block.used_tokens].contiguous(), f"kv-{uuid.uuid4().hex}-v")
            except Exception:
                self.storage.delete(key_id)
                raise
            old_key, old_value = block.key_id, block.value_id
            block.key_id, block.value_id = key_id, value_id
            block.dirty = False
            for tensor_id in (old_key, old_value):
                if tensor_id is not None:
                    self.storage.delete(tensor_id)
        block.key = block.value = None
        self.offload_count += 1
        return True

    def reclaim_to(self, capacity_bytes: int, policy: str = "lru"):
        with self._lock:
            limit = max(0, capacity_bytes)
            while self.resident_bytes > limit:
                candidates = [block for block in self._blocks.values()
                              if block.key is not None and not block.pin_count]
                if not candidates:
                    break
                free = [block for block in candidates if block.ref_count == 0]
                eligible = free or candidates
                victim = min(eligible, key=lambda b: b.last_access if policy == "lru" else b.assigned_at)
                self._offload(victim)

    def reclaim_free(self):
        """Release unused resident buffers without disturbing active KV history."""
        with self._lock:
            for block in self._blocks.values():
                if block.ref_count == 0 and block.key is not None:
                    self._offload(block)

    def snapshot(self):
        with self._lock:
            active = [block for block in self._blocks.values() if block.ref_count]
            active_resident = [block for block in active if block.key is not None]
            block_details = [{"physical_id": block.physical_id, "allocated": block.ref_count > 0,
                              "ref_count": block.ref_count, "resident": block.key is not None,
                              "offloaded": bool(block.ref_count and block.used_tokens and block.key is None),
                              "used_tokens": block.used_tokens, "capacity_tokens": block.capacity_tokens}
                             for block in list(self._blocks.values())[:512]]
            mappings = []
            if self.memory_manager is not None:
                for cache in self.memory_manager.kv_caches:
                    for layer, entries in cache.block_table().items():
                        for entry in entries:
                            mappings.append({"sequence_id": cache.sequence_id, "layer": layer,
                                             **entry})
                            if len(mappings) >= 2048:
                                break
                        if len(mappings) >= 2048:
                            break
                    if len(mappings) >= 2048:
                        break
            resident = self.resident_bytes
            used = sum(block.logical_bytes for block in active_resident)
            active_capacity = sum(block.capacity_bytes for block in active_resident)
            return {"block_size_tokens": self.block_size,
                    "sequence_count": len(self.memory_manager.kv_caches) if self.memory_manager is not None else None,
                    "physical_blocks": len(self._blocks), "active_blocks": len(active),
                    "free_blocks": sum(map(len, self._free.values())), "shared_blocks": sum(block.ref_count > 1 for block in active),
                    "offloaded_blocks": sum(block.ref_count > 0 and block.used_tokens > 0 and block.key is None
                                             for block in self._blocks.values()),
                    "blocks": block_details, "mappings": mappings,
                    "resident_bytes": resident, "peak_resident_bytes": self.peak_resident_bytes,
                    "free_resident_bytes": resident - active_capacity,
                    "shared_resident_capacity_avoided_bytes": sum(
                        (block.ref_count - 1) * block.capacity_bytes for block in active_resident),
                    "materialization_live_bytes": self.materialization_live_bytes,
                    "materialization_peak_bytes": self.materialization_peak_bytes,
                    "logical_unique_bytes": sum(block.logical_bytes for block in active),
                    "offloaded_unique_bytes": sum(block.logical_bytes for block in active if block.key is None),
                    "internal_fragmentation_bytes": active_capacity - used,
                    "block_utilization": sum(block.used_tokens for block in active) /
                    (len(active) * self.block_size) if active else None,
                    "allocation_count": self.allocation_count, "reuse_count": self.reuse_count,
                    "copy_on_write_count": self.copy_on_write_count,
                    "offload_count": self.offload_count,
                    "allocation_seconds": self.allocation_seconds + self.buffer_allocation_seconds,
                    "buffer_allocation_count": self.buffer_allocation_count,
                    "buffer_allocation_seconds": self.buffer_allocation_seconds}
