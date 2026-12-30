"""Per-sequence logical KV tables over reusable physical blocks."""

import time
import uuid
import weakref
from functools import wraps
from threading import RLock
from typing import Optional, Tuple

import torch

from .kv_pool import KVBlockPool, KVCacheBlock
from .storage import TensorStorage


KVBlock = KVCacheBlock  # Keep the previous public import name.


def _synchronized(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapped


class KVCacheManager:
    """One sequence's logical tables; physical slots can be shared or offloaded."""

    def __init__(self, storage: TensorStorage, ram_budget_bytes: int,
                 block_size: int = 16, policy: str = "fifo", memory_manager=None,
                 *, pool: Optional[KVBlockPool] = None, sequence_id: Optional[str] = None):
        if ram_budget_bytes <= 0 or block_size <= 0:
            raise ValueError("ram_budget_bytes and block_size must be positive")
        if policy not in {"fifo", "lru"}:
            raise ValueError("KV cache policy must be 'fifo' or 'lru'")
        self.storage, self.ram_budget_bytes = storage, ram_budget_bytes
        self.block_size, self.policy, self.memory_manager = block_size, policy, memory_manager
        self._lock = memory_manager._lock if memory_manager is not None else (pool._lock if pool else RLock())
        shared = pool or (memory_manager.kv_pool if memory_manager is not None else None)
        if shared is not None and (shared.storage is not storage or shared.block_size != block_size):
            raise ValueError("shared KV pool requires the same storage and block size")
        self.pool = shared or KVBlockPool(storage, block_size, memory_manager, self._lock)
        self.sequence_id = sequence_id or uuid.uuid4().hex
        self._tables = {}
        self._lengths = {}
        self._next_token = 0
        self.retrieval_count = 0
        self.retrieval_seconds = 0.0
        self.bytes_loaded = 0
        self.materialization_seconds = 0.0
        self.materialization_bytes_total = 0
        self.materialization_live_bytes = 0
        self.materialization_peak_bytes = 0
        self.append_transfer_bytes_total = 0
        if memory_manager is not None:
            memory_manager.attach_kv_cache(self)

    @property
    @_synchronized
    def sequence_length(self) -> int:
        return self._next_token

    @property
    @_synchronized
    def logical_bytes(self) -> int:
        return sum(self.pool.block(pid).logical_bytes for table in self._tables.values() for pid in table)

    @property
    @_synchronized
    def resident_bytes(self) -> int:
        return sum(self.pool.block(pid).resident_bytes for table in self._tables.values() for pid in table)

    @property
    @_synchronized
    def offloaded_bytes(self) -> int:
        return sum(block.logical_bytes for table in self._tables.values() for pid in table
                   if (block := self.pool.block(pid)).key is None)

    @_synchronized
    def block_table(self, layer: Optional[int] = None):
        """Return logical order and physical IDs without exposing tensor buffers."""
        result = {}
        for index in ([layer] if layer is not None else sorted(self._tables)):
            position, entries = 0, []
            for logical_index, pid in enumerate(self._tables.get(index, [])):
                block = self.pool.block(pid)
                entries.append({"logical_index": logical_index, "physical_id": pid,
                                "start": position, "end": position + block.used_tokens,
                                "ref_count": block.ref_count, "resident": block.key is not None})
                position += block.used_tokens
            result[index] = entries
        return result

    @_synchronized
    def fork(self, sequence_id: Optional[str] = None):
        """Share prefix blocks; a later partial-block append copies on write."""
        if any(length != self._next_token for length in self._lengths.values()):
            raise RuntimeError("cannot fork KV history while layer updates are incomplete")
        clone = type(self)(self.storage, self.ram_budget_bytes, self.block_size,
                           self.policy, self.memory_manager, pool=self.pool, sequence_id=sequence_id)
        try:
            for layer, table in self._tables.items():
                clone._tables[layer] = []
                for pid in table:
                    self.pool.retain(pid)
                    clone._tables[layer].append(pid)
            clone._lengths = dict(self._lengths)
            clone._next_token = self._next_token
            return clone
        except Exception:
            clone.clear()
            if self.memory_manager is not None:
                self.memory_manager.detach_kv_cache(clone)
            raise

    @_synchronized
    def share_prefix_from(self, source, token_count: int) -> None:
        """Retain complete immutable blocks from a compatible sequence."""
        if self._tables or self._next_token:
            raise RuntimeError("target KV sequence is not empty")
        if self.pool is not source.pool or token_count < 1 or token_count % self.block_size:
            raise ValueError("prefix requires the same pool and complete blocks")
        with source._lock:
            if not source._lengths or any(length < token_count for length in source._lengths.values()):
                raise ValueError("prefix is incomplete for one or more model layers")
            count = token_count // self.block_size
            if any(len(table) < count or any(self.pool.block(pid).used_tokens != self.block_size
                       for pid in table[:count]) for table in source._tables.values()):
                raise ValueError("prefix contains an incomplete physical block")
            try:
                for layer, table in source._tables.items():
                    self._tables[layer] = []
                    for pid in table[:count]:
                        self.pool.retain(pid)
                        self._tables[layer].append(pid)
                    self._lengths[layer] = token_count
                self._next_token = token_count
            except Exception:
                self.clear()
                raise

    @_synchronized
    def fork_prefix(self, token_count: int, sequence_id: Optional[str] = None):
        clone = type(self)(self.storage, self.ram_budget_bytes, self.block_size,
                           self.policy, self.memory_manager, pool=self.pool, sequence_id=sequence_id)
        try:
            clone.share_prefix_from(self, token_count)
            return clone
        except Exception:
            clone.clear()
            if self.memory_manager is not None:
                self.memory_manager.detach_kv_cache(clone)
            raise

    @_synchronized
    def append(self, layer: int, key: torch.Tensor, value: torch.Tensor) -> None:
        if (key.shape != value.shape or key.ndim != 4 or key.shape[0] != 1 or
                key.shape[2] < 1 or key.dtype != value.dtype):
            raise ValueError("key and value must match [1, heads, tokens, head_dim] shapes")
        existing = self._tables.get(layer, [])
        if existing:
            first = self.pool.block(existing[0])
            if (first.heads, first.head_dim, first.dtype) != (key.shape[1], key.shape[3], key.dtype):
                raise ValueError("KV geometry or dtype changed within a sequence")
        key_cpu, value_cpu = key.detach().contiguous().cpu(), value.detach().contiguous().cpu()
        if key.device.type != "cpu":
            self.append_transfer_bytes_total += 2 * key.numel() * key.element_size()
        table = self._tables.setdefault(layer, [])
        offset = 0
        while offset < key.shape[2]:
            created = False
            if table and self.pool.block(table[-1]).used_tokens < self.block_size:
                block = self.pool.copy_on_write(table[-1])
                table[-1] = block.physical_id
            else:
                block = self.pool.allocate(key.shape[1], key.shape[3], key.dtype)
                table.append(block.physical_id)
                created = True
            block.pin_count += 1
            try:
                self.pool.ensure_resident(block)
                count = min(self.block_size - block.used_tokens, key.shape[2] - offset)
                start = block.used_tokens
                block.key[:, :, start:start + count].copy_(key_cpu[:, :, offset:offset + count])
                block.value[:, :, start:start + count].copy_(value_cpu[:, :, offset:offset + count])
                block.used_tokens += count
                block.dirty = True
                block.last_access = time.monotonic()
                offset += count
            except Exception:
                if created:
                    table.pop()
                    self.pool.release(block.physical_id)
                raise
            finally:
                block.pin_count -= 1
            self._fit_ram_budget()
        self._lengths[layer] = self._lengths.get(layer, 0) + key.shape[2]
        self._next_token = max(self._next_token, self._lengths[layer])

    def _release_materialization(self, size: int):
        with self._lock:
            self.materialization_live_bytes -= size
            self.pool.materialization_released(size)

    @_synchronized
    def get(self, layer: int, start: int = 0, end: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        end = self._next_token if end is None else end
        if not 0 <= start < end <= self._lengths.get(layer, 0):
            raise KeyError(f"KV history unavailable for layer {layer}: [{start}, {end})")
        table = self._tables[layer]
        first = self.pool.block(table[0])
        shape = (1, first.heads, end - start, first.head_dim)
        started = time.perf_counter()
        key_out, value_out = torch.empty(shape, dtype=first.dtype), torch.empty(shape, dtype=first.dtype)
        bytes_each = key_out.numel() * key_out.element_size()
        self.materialization_live_bytes += 2 * bytes_each
        self.materialization_peak_bytes = max(self.materialization_peak_bytes, self.materialization_live_bytes)
        self.materialization_bytes_total += 2 * bytes_each
        self.pool.materialization_added(2 * bytes_each)
        weakref.finalize(key_out, self._release_materialization, bytes_each)
        weakref.finalize(value_out, self._release_materialization, bytes_each)
        cursor = 0
        for pid in table:
            block = self.pool.block(pid)
            block_end = cursor + block.used_tokens
            if block_end > start and cursor < end:
                offloaded = block.key is None
                self.pool.ensure_resident(block)
                if offloaded:
                    self.bytes_loaded += block.logical_bytes
                left, right = max(start, cursor) - cursor, min(end, block_end) - cursor
                dest = max(start, cursor) - start
                key_out[:, :, dest:dest + right - left].copy_(block.key[:, :, left:right])
                value_out[:, :, dest:dest + right - left].copy_(block.value[:, :, left:right])
            cursor = block_end
            if cursor >= end:
                break
        elapsed = time.perf_counter() - started
        self.retrieval_count += 1
        self.retrieval_seconds += elapsed
        self.materialization_seconds += elapsed
        self._fit_ram_budget()
        return key_out, value_out

    @_synchronized
    def offload(self, layer: Optional[int] = None) -> None:
        for index in ([layer] if layer is not None else list(self._tables)):
            for pid in self._tables.get(index, []):
                self.pool._offload(self.pool.block(pid))

    @_synchronized
    def clear(self) -> None:
        tables = self._tables
        self._tables, self._lengths, self._next_token = {}, {}, 0
        errors = []
        for table in tables.values():
            for pid in table:
                try:
                    self.pool.release(pid)
                except Exception as exc:
                    errors.append(str(exc))
        if errors:
            raise RuntimeError("KV sequence cleanup failed: " + "; ".join(errors))

    @_synchronized
    def reclaim_to(self, capacity_bytes: int) -> None:
        while self.resident_bytes > max(0, capacity_bytes):
            candidates = [self.pool.block(pid) for table in self._tables.values() for pid in table]
            candidates = [block for block in candidates if block.key is not None and not block.pin_count]
            if not candidates:
                break
            victim = min(candidates, key=lambda b: b.last_access if self.policy == "lru" else b.assigned_at)
            self.pool._offload(victim)

    def _fit_ram_budget(self) -> None:
        self.reclaim_to(self.ram_budget_bytes)
        if self.memory_manager is not None:
            self.memory_manager.reclaim_kv_to(max(0, self.memory_manager.budget_bytes
                - self.memory_manager.managed_bytes - self.memory_manager.reserved_bytes))
        else:
            self.pool.reclaim_to(self.ram_budget_bytes, self.policy)
