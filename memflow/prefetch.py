"""Background tensor prefetching for sequential execution."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import RLock
from time import perf_counter
from typing import Dict, Iterable, Optional


@dataclass(frozen=True)
class PrefetchStats:
    prefetch_hits: int = 0
    wasted_prefetches: int = 0
    waiting_seconds: float = 0.0
    bytes_loaded: int = 0


class Prefetcher:
    """Deduplicated, bounded background loader for tensor IDs."""

    def __init__(self, manager, depth: int = 1, enabled: bool = True):
        if depth < 0:
            raise ValueError("prefetch depth must be non-negative")
        self.manager = manager
        self.depth = depth
        self.enabled = enabled
        self._executor = ThreadPoolExecutor(max_workers=max(1, depth), thread_name_prefix="memflow-prefetch")
        self._futures: Dict[str, Future] = {}
        self._lock = RLock()
        self._stats = PrefetchStats()
        self._configured_depth = depth

    @property
    def stats(self) -> PrefetchStats:
        with self._lock:
            return self._stats

    def schedule(self, tensor_ids: Iterable[str]) -> list[str]:
        if not self.enabled:
            return []
        scheduled = []
        with self._lock:
            for tensor_id in list(tensor_ids)[: self.depth]:
                if tensor_id in self._futures or self.manager.is_resident(tensor_id):
                    continue
                if not self.manager.reserve_for_prefetch(tensor_id):
                    continue
                self._futures[tensor_id] = self._executor.submit(self._load, tensor_id)
                scheduled.append(tensor_id)
        return scheduled

    def adapt(self, available_bytes: int, io_seconds: float, compute_seconds: float) -> None:
        """Adjust depth conservatively from observed slack and overlap."""
        if not self.enabled or self._configured_depth == 0:
            return
        if io_seconds > compute_seconds * 1.25 and available_bytes > 0:
            self.depth = min(self._configured_depth, self.depth + 1)
        elif io_seconds < compute_seconds * 0.5 or available_bytes < 1:
            self.depth = max(1, self.depth - 1)

    def wait(self, tensor_id: str) -> None:
        with self._lock:
            future = self._futures.pop(tensor_id, None)
        if future is None:
            return
        started = perf_counter()
        future.result()
        waited = perf_counter() - started
        with self._lock:
            stats = self._stats
            self._stats = PrefetchStats(stats.prefetch_hits + 1, stats.wasted_prefetches,
                                        stats.waiting_seconds + waited, stats.bytes_loaded)

    def cancel(self, tensor_ids: Optional[Iterable[str]] = None) -> None:
        targets = set(tensor_ids) if tensor_ids is not None else None
        with self._lock:
            for tensor_id, future in list(self._futures.items()):
                if targets is not None and tensor_id not in targets:
                    continue
                if future.cancel():
                    self.manager.release_prefetch_reservation(tensor_id)
                    del self._futures[tensor_id]
                    stats = self._stats
                    self._stats = PrefetchStats(stats.prefetch_hits, stats.wasted_prefetches + 1,
                                                stats.waiting_seconds, stats.bytes_loaded)

    def close(self) -> None:
        self.cancel()
        self._executor.shutdown(wait=True, cancel_futures=True)

    def _load(self, tensor_id: str) -> None:
        self.manager.prefetch(tensor_id)
        with self._lock:
            stats = self._stats
            self._stats = PrefetchStats(stats.prefetch_hits, stats.wasted_prefetches,
                                        stats.waiting_seconds, stats.bytes_loaded +
                                        self.manager.records[tensor_id].metadata.logical_size_bytes)
