"""Budgeted resident-tensor management over :mod:`memflow.storage`."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Deque, Dict, Iterator, Optional, Union
from threading import RLock

import torch
import time

from .metadata import TensorMetadata
from .profiler import ProcessMemory, process_memory
from .storage import TensorStorage
from .eviction import EvictionPolicy, make_policy
from .device import DeviceBackend


@dataclass
class TensorRecord:
    """Manager state for one registered tensor."""

    metadata: TensorMetadata
    tensor: Optional[torch.Tensor] = None
    access_count: int = 0
    last_access_time: Optional[datetime] = None
    pin_count: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    storage_dtype: Optional[str] = None
    computation_dtype: Optional[str] = None
    dequantization_seconds: float = 0.0
    device_transfer_seconds: float = 0.0
    device_transfer_count: int = 0

    @property
    def resident(self) -> bool:
        return self.tensor is not None

    @property
    def resident_device(self) -> Optional[str]:
        return str(self.tensor.device) if self.tensor is not None else None


class MemoryManager:
    """Keep registered tensors within a logical-byte resident memory budget."""

    def __init__(self, budget_bytes: int, storage: Optional[TensorStorage] = None,
                 policy: Union[str, EvictionPolicy] = "fifo", device: Union[str, DeviceBackend] = "cpu"):
        if budget_bytes <= 0:
            raise ValueError("budget_bytes must be greater than zero")
        self.budget_bytes = budget_bytes
        self.storage = storage or TensorStorage()
        self.policy = make_policy(policy)
        self.backend = device if isinstance(device, DeviceBackend) else DeviceBackend(device)
        self._records: Dict[str, TensorRecord] = {}
        self._fifo: Deque[str] = deque()
        self.current_managed_bytes = 0
        self.peak_managed_bytes = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.eviction_count = 0
        self.bytes_evicted = 0
        self._lock = RLock()
        self._prefetch_reservations: Dict[str, int] = {}
        self._kv_caches = []
        self._kv_pool = None

    @property
    def kv_pool(self):
        with self._lock:
            return self._kv_pool

    @property
    def kv_caches(self):
        with self._lock:
            return tuple(self._kv_caches)

    def _kv_resident_bytes(self):
        return self._kv_pool.resident_bytes if self._kv_pool is not None else 0

    def reclaim_kv_to(self, capacity_bytes: int) -> None:
        """Reclaim resident blocks across sessions under the shared cache lock."""
        with self._lock:
            if self._kv_pool is not None:
                self._kv_pool.reclaim_to(capacity_bytes)

    def ensure_kv_allocation(self, required_bytes: int) -> None:
        """Make capacity for one fixed KV slot, including in-flight reservations."""
        with self._lock:
            if required_bytes > self.budget_bytes:
                raise MemoryError(f"KV block requires {required_bytes} bytes, larger than cache budget")
            self._make_room(required_bytes + self.reserved_bytes)
            if self.current_managed_bytes + self._kv_resident_bytes() + self.reserved_bytes + required_bytes > self.budget_bytes:
                raise MemoryError("KV block allocation exceeds shared managed cache capacity")

    def attach_kv_cache(self, cache) -> None:
        """Coordinate resident KV blocks with weight and transfer capacity."""
        with self._lock:
            if cache not in self._kv_caches:
                if any(item.sequence_id == cache.sequence_id for item in self._kv_caches):
                    raise ValueError(f"duplicate KV sequence ID: {cache.sequence_id}")
                if self._kv_pool is not None and self._kv_pool is not cache.pool:
                    raise RuntimeError("KV caches must share one physical block pool")
                self._kv_pool = cache.pool
                self._kv_caches.append(cache)
            self.reclaim_kv_to(max(0, self.budget_bytes - self.current_managed_bytes - self.reserved_bytes))

    def detach_kv_cache(self, cache) -> None:
        with self._lock:
            if cache in self._kv_caches:
                self._kv_caches.remove(cache)
            if not self._kv_caches and self._kv_pool is not None:
                self._kv_pool.reclaim_to(0)
                self._kv_pool = None

    def is_resident(self, tensor_id: str) -> bool:
        with self._lock:
            return self._record(tensor_id).resident

    def reserve_for_prefetch(self, tensor_id: str) -> bool:
        with self._lock:
            record = self._record(tensor_id)
            if record.resident or tensor_id in self._prefetch_reservations:
                return False
            size = record.metadata.logical_size_bytes
            kv_bytes = self._kv_resident_bytes()
            if size > self.budget_bytes or self.current_managed_bytes + kv_bytes + sum(self._prefetch_reservations.values()) + size > self.budget_bytes:
                return False
            self._prefetch_reservations[tensor_id] = size
            return True

    def release_prefetch_reservation(self, tensor_id: str) -> None:
        with self._lock:
            self._prefetch_reservations.pop(tensor_id, None)

    def prefetch(self, tensor_id: str) -> None:
        with self._lock:
            self._prefetch_reservations.pop(tensor_id, None)
            self.retrieve(tensor_id)

    @property
    def managed_bytes(self) -> int:
        with self._lock:
            return self.current_managed_bytes

    @property
    def managed_cpu_bytes(self) -> int:
        return self.managed_bytes if self.backend.name == "cpu" else 0

    @property
    def managed_mps_bytes(self) -> int:
        return self.managed_bytes if self.backend.name == "mps" else 0

    @property
    def reserved_bytes(self) -> int:
        with self._lock:
            return sum(self._prefetch_reservations.values())

    def set_budget(self, budget_bytes: int) -> bool:
        """Change capacity and evict only unpinned tensors when possible."""
        if budget_bytes <= 0:
            raise ValueError("budget_bytes must be greater than zero")
        with self._lock:
            previous = self.budget_bytes
            self.budget_bytes = budget_bytes
            try:
                self._make_room(self.reserved_bytes)
            except MemoryError:
                self.budget_bytes = previous
                return False
            kv_bytes = self._kv_resident_bytes()
            return self.current_managed_bytes + kv_bytes + self.reserved_bytes <= self.budget_bytes

    @property
    def records(self) -> Dict[str, TensorRecord]:
        """Return the registry for inspection; tensor references are not copied."""
        return self._records

    def register(self, tensor: torch.Tensor, tensor_id: Optional[str] = None) -> str:
        """Persist and make a tensor resident, evicting unpinned tensors FIFO."""
        with self._lock:
            if tensor.device.type != "cpu":
                tensor = tensor.cpu()
            metadata_bytes = tensor.numel() * tensor.element_size()
            if metadata_bytes > self.budget_bytes:
                raise MemoryError(f"tensor requires {metadata_bytes} bytes, larger than budget {self.budget_bytes}")
            tensor_id = self.storage.save(tensor, tensor_id)
            self._make_room(metadata_bytes + self.reserved_bytes)
            resident = self.backend.materialize(tensor)
            self.backend.synchronize()
            record = TensorRecord(metadata=self.storage.load(tensor_id).metadata, tensor=resident)
            self._records[tensor_id] = record
            self._fifo.append(tensor_id)
            self.current_managed_bytes += metadata_bytes
            self.peak_managed_bytes = max(self.peak_managed_bytes, self.current_managed_bytes)
            return tensor_id

    def register_offloaded(self, tensor_id: str) -> None:
        """Register an existing storage entry without materializing it."""
        with self._lock:
            if tensor_id in self._records:
                return
            metadata = self.storage.load(tensor_id).metadata
            if metadata.logical_size_bytes > self.budget_bytes:
                raise MemoryError(f"tensor requires {metadata.logical_size_bytes} bytes, larger than budget {self.budget_bytes}")
            self._records[tensor_id] = TensorRecord(metadata=metadata)

    def retrieve(self, tensor_id: str) -> torch.Tensor:
        """Return a resident tensor, loading it from disk when offloaded."""
        with self._lock:
            record = self._record(tensor_id)
            if not record.resident:
                self.cache_misses += 1
                size = record.metadata.logical_size_bytes
                if size > self.budget_bytes:
                    raise MemoryError(f"tensor requires {size} bytes, larger than budget {self.budget_bytes}")
                self._make_room(size + self.reserved_bytes)
                started = time.perf_counter()
                loaded = self.storage.load(tensor_id).materialize()
                transfer_started = time.perf_counter()
                resident = self.backend.materialize(loaded)
                self.backend.synchronize()
                if self.backend.name == "mps":
                    record.device_transfer_seconds += time.perf_counter() - transfer_started
                    record.device_transfer_count += 1
                del loaded
                record.tensor = resident
                if hasattr(self.policy, "observe_reload"):
                    self.policy.observe_reload(tensor_id, time.perf_counter() - started)
                self.current_managed_bytes += size
                self.peak_managed_bytes = max(self.peak_managed_bytes, self.current_managed_bytes)
                self._fifo.append(tensor_id)
            else:
                self.cache_hits += 1
            record.access_count += 1
            if hasattr(self.policy, "observe_access"):
                self.policy.observe_access(tensor_id)
            record.last_access_time = datetime.now(timezone.utc)
            return record.tensor  # type: ignore[return-value]

    def release(self, tensor_id: str) -> None:
        """Release a resident reference while retaining its disk-backed copy."""
        self.offload(tensor_id)

    def offload(self, tensor_id: str) -> None:
        with self._lock:
            record = self._record(tensor_id)
            if record.pin_count:
                raise RuntimeError(f"cannot offload pinned tensor: {tensor_id}")
            if record.tensor is not None:
                record.tensor = None
                self.current_managed_bytes -= record.metadata.logical_size_bytes

    @contextmanager
    def pin(self, tensor_id: str) -> Iterator[torch.Tensor]:
        """Pin a retrieved tensor for the duration of a context."""
        with self._lock:
            record = self._record(tensor_id)
            record.pin_count += 1
        try:
            yield self.retrieve(tensor_id)
        finally:
            with self._lock:
                record.pin_count -= 1

    def process_memory(self) -> ProcessMemory:
        """Report actual process memory separately from managed cache memory."""
        return process_memory()

    def _make_room(self, required: int, exclude: Optional[str] = None) -> None:
        self.reclaim_kv_to(max(0, self.budget_bytes - self.current_managed_bytes - required))
        while self.current_managed_bytes + self._kv_resident_bytes() + required > self.budget_bytes:
            excluded_tensor = None
            if exclude is not None and self._records[exclude].resident:
                excluded_tensor = self._records[exclude].tensor
                self._records[exclude].tensor = None
            candidate = self.policy.select_victim(self._records, self._fifo)
            if excluded_tensor is not None:
                self._records[exclude].tensor = excluded_tensor
            if candidate is None:
                raise MemoryError("cache budget cannot be satisfied: resident weights or KV blocks are pinned")
            record = self._records[candidate]
            record.tensor = None
            self.current_managed_bytes -= record.metadata.logical_size_bytes
            self.eviction_count += 1
            self.bytes_evicted += record.metadata.logical_size_bytes
            self._fifo = deque(item for item in self._fifo if item != candidate)

    def _record(self, tensor_id: str) -> TensorRecord:
        try:
            return self._records[tensor_id]
        except KeyError as exc:
            raise KeyError(f"unknown tensor ID: {tensor_id}") from exc
