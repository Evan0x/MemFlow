"""One logical accounting view over weight cache, KV blocks, and reservations."""

import time
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ManagedMemorySnapshot:
    timestamp: float
    budget_bytes: int
    weight_resident_bytes: int
    kv_resident_bytes: int
    kv_offloaded_bytes: int
    kv_logical_bytes: int
    in_flight_reservations_bytes: int
    managed_resident_bytes: int
    committed_bytes: int
    available_bytes: int
    managed_cpu_bytes: int
    managed_mps_bytes: int

    def to_dict(self):
        return asdict(self)


class SharedMemoryAccounting:
    """Read the manager's shared lock; never sum these values with process RSS."""

    def __init__(self, manager, kv_cache=None):
        self.manager = manager
        self.kv_cache = kv_cache

    def snapshot(self) -> ManagedMemorySnapshot:
        with self.manager._lock:
            weights = self.manager.current_managed_bytes
            reserved = sum(self.manager._prefetch_reservations.values())
            caches = self.manager.kv_caches or ((self.kv_cache,) if self.kv_cache is not None else ())
            kv_resident = sum(cache.resident_bytes for cache in caches)
            kv_logical = sum(cache.logical_bytes for cache in caches)
            resident = weights + kv_resident
            committed = resident + reserved
            return ManagedMemorySnapshot(
                time.time(), self.manager.budget_bytes, weights, kv_resident,
                kv_logical - kv_resident, kv_logical, reserved, resident, committed,
                max(0, self.manager.budget_bytes - committed),
                self.manager.managed_cpu_bytes + kv_resident,
                self.manager.managed_mps_bytes)
