"""Block-based CPU/disk KV-cache management for autoregressive inference."""

import time
import uuid
from dataclasses import dataclass
from functools import wraps
from threading import RLock
from typing import Dict, List, Optional, Tuple

import torch

from .storage import TensorStorage


def _synchronized(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapped


@dataclass
class KVBlock:
    layer: int
    start: int
    end: int
    key_id: str
    value_id: str
    logical_bytes: int
    key: Optional[torch.Tensor] = None
    value: Optional[torch.Tensor] = None
    last_access: float = 0.0

    @property
    def resident_bytes(self) -> int:
        return self.logical_bytes if self.key is not None and self.value is not None else 0


class KVCacheManager:
    """Never-discarding KV cache with a bounded RAM working set."""

    def __init__(self, storage: TensorStorage, ram_budget_bytes: int,
                 block_size: int = 16, policy: str = "fifo", memory_manager=None):
        if ram_budget_bytes <= 0 or block_size <= 0:
            raise ValueError("ram_budget_bytes and block_size must be positive")
        if policy not in {"fifo", "lru"}:
            raise ValueError("KV cache policy must be 'fifo' or 'lru'")
        self.storage, self.ram_budget_bytes = storage, ram_budget_bytes
        self.block_size, self.policy, self.memory_manager = block_size, policy, memory_manager
        self._lock = memory_manager._lock if memory_manager is not None else RLock()
        self._blocks: Dict[int, List[KVBlock]] = {}
        self._next_token = 0
        self.retrieval_count = 0
        self.retrieval_seconds = 0.0
        self.bytes_loaded = 0
        if memory_manager is not None:
            memory_manager.attach_kv_cache(self)

    @property
    @_synchronized
    def sequence_length(self) -> int:
        return self._next_token

    @property
    @_synchronized
    def logical_bytes(self) -> int:
        return sum(block.logical_bytes for blocks in self._blocks.values() for block in blocks)

    @property
    @_synchronized
    def resident_bytes(self) -> int:
        return sum(block.resident_bytes for blocks in self._blocks.values() for block in blocks)

    @property
    @_synchronized
    def offloaded_bytes(self) -> int:
        return self.logical_bytes - self.resident_bytes

    @_synchronized
    def append(self, layer: int, key: torch.Tensor, value: torch.Tensor) -> None:
        if key.shape != value.shape or key.ndim != 4:
            raise ValueError("key and value must match [batch, heads, tokens, head_dim] shapes")
        count = key.shape[2]
        start = self._blocks.get(layer, [])[-1].end if self._blocks.get(layer) else 0
        for offset in range(0, count, self.block_size):
            key_part = key[:, :, offset:offset + self.block_size].contiguous().cpu()
            value_part = value[:, :, offset:offset + self.block_size].contiguous().cpu()
            key_id = self.storage.save(key_part, f"kv-{uuid.uuid4().hex}-k")
            value_id = self.storage.save(value_part, f"kv-{uuid.uuid4().hex}-v")
            block = KVBlock(layer, start + offset, start + offset + key_part.shape[2], key_id, value_id,
                            2 * key_part.numel() * key_part.element_size(), key_part, value_part, time.monotonic())
            self._blocks.setdefault(layer, []).append(block)
            self._fit_ram_budget()
        self._next_token = max(self._next_token, start + count)

    @_synchronized
    def get(self, layer: int, start: int = 0, end: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        end = self._next_token if end is None else end
        blocks = [block for block in self._blocks.get(layer, []) if block.start < end and block.end > start]
        if not blocks or blocks[0].start > start or blocks[-1].end < end:
            raise KeyError(f"KV history unavailable for layer {layer}: [{start}, {end})")
        keys, values = [], []
        started = time.perf_counter()
        for block in blocks:
            if block.key is None or block.value is None:
                block.key = self.storage.load(block.key_id).materialize()
                block.value = self.storage.load(block.value_id).materialize()
                self.bytes_loaded += block.logical_bytes
            block.last_access = time.monotonic()
            left, right = max(start, block.start) - block.start, min(end, block.end) - block.start
            keys.append(block.key[:, :, left:right]); values.append(block.value[:, :, left:right])
        self.retrieval_count += 1; self.retrieval_seconds += time.perf_counter() - started
        self._fit_ram_budget()
        return torch.cat(keys, dim=2), torch.cat(values, dim=2)

    @_synchronized
    def offload(self, layer: Optional[int] = None) -> None:
        for blocks in self._blocks.values():
            for block in blocks:
                if layer is None or block.layer == layer:
                    block.key = None; block.value = None

    @_synchronized
    def clear(self) -> None:
        for blocks in self._blocks.values():
            for block in blocks:
                self.storage.delete(block.key_id); self.storage.delete(block.value_id)
        self._blocks.clear(); self._next_token = 0

    @_synchronized
    def reclaim_to(self, capacity_bytes: int) -> None:
        """Offload reusable RAM blocks; retain every disk-backed token range."""
        while self.resident_bytes > max(0, capacity_bytes):
            candidates = [block for blocks in self._blocks.values() for block in blocks if block.key is not None]
            if not candidates:
                break
            victim = min(candidates, key=lambda b: b.last_access) if self.policy == "lru" else min(candidates, key=lambda b: (b.layer, b.start))
            victim.key = None; victim.value = None

    def _available_ram(self) -> int:
        if self.memory_manager is None:
            return self.ram_budget_bytes
        return max(0, min(self.ram_budget_bytes,
                          self.memory_manager.budget_bytes - self.memory_manager.managed_bytes - self.memory_manager.reserved_bytes))

    def _fit_ram_budget(self) -> None:
        if self.memory_manager is not None:
            self.reclaim_to(self.ram_budget_bytes)
            self.memory_manager.reclaim_kv_to(
                max(0, self.memory_manager.budget_bytes - self.memory_manager.managed_bytes
                    - self.memory_manager.reserved_bytes))
        else:
            self.reclaim_to(self._available_ram())
