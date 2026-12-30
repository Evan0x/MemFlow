"""Predictive scheduling over execution graphs and the existing prefetcher."""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class SchedulingDecision:
    tensor_id: str
    action: str
    scheduled_at: float
    deadline: int
    estimated_load_seconds: float
    useful: Optional[bool] = None


class PredictiveScheduler:
    """Create conservative lookahead plans and delegate transfers to Prefetcher."""

    def __init__(self, graph, manager, prefetcher, lookahead: int = 2, enabled: bool = True):
        if lookahead < 0:
            raise ValueError("lookahead must be non-negative")
        self.graph = graph
        self.manager = manager
        self.prefetcher = prefetcher
        self.lookahead = lookahead
        self.enabled = enabled
        self.decisions: List[SchedulingDecision] = []
        self.timeline: List[Dict] = []
        self.prediction_errors = []
        self.missed_deadlines = 0
        self.io_wait_seconds = 0.0
        self.useful_prefetches = 0
        self.scheduling_overhead_seconds = 0.0
        self._scheduled: Dict[str, int] = {}

    def estimate_load_seconds(self, tensor_id: str) -> float:
        size = self.manager.records[tensor_id].metadata.logical_size_bytes
        record = self.manager.records[tensor_id]
        dequant = record.dequantization_seconds / max(1, record.access_count)
        transfer = record.device_transfer_seconds / max(1, record.device_transfer_count)
        stats = self.manager.storage.stats
        throughput = stats.bytes_read / stats.io_duration_seconds if stats.io_duration_seconds > 0 else 0
        return (size / throughput if throughput > 0 else 0.0) + transfer + dequant

    def prepare(self, position: int) -> None:
        """Schedule predicted requirements; silently falls back to reactive loading."""
        started = time.perf_counter()
        if not self.enabled or self.lookahead == 0:
            return
        requirements = self.graph.upcoming_requirements(position, self.lookahead)
        unscheduled = [tensor_id for tensor_id in requirements
                       if tensor_id not in self._scheduled and not self.manager.is_resident(tensor_id)]
        if not unscheduled:
            return
        scheduled = self.prefetcher.schedule(unscheduled)
        now = time.perf_counter()
        for offset, tensor_id in enumerate(scheduled):
            self._scheduled[tensor_id] = position + offset + 1
            self.decisions.append(SchedulingDecision(
                tensor_id, "prefetch", now, self._scheduled[tensor_id],
                self.estimate_load_seconds(tensor_id)))
        self.scheduling_overhead_seconds += time.perf_counter() - started

    def wait(self, tensor_id: str) -> float:
        was_resident = self.manager.is_resident(tensor_id)
        started = time.perf_counter()
        self.prefetcher.wait(tensor_id)
        waited = time.perf_counter() - started
        if tensor_id in self._scheduled:
            useful = not was_resident and self.manager.is_resident(tensor_id)
            self.useful_prefetches += int(useful)
            self._scheduled.pop(tensor_id, None)
            if waited > self.estimate_load_seconds(tensor_id):
                self.missed_deadlines += 1
            self.io_wait_seconds += waited
        return waited

    def revise(self, position: int, computation_seconds: float, io_seconds: float) -> None:
        self.timeline.append({"position": position, "computation_seconds": computation_seconds,
                              "io_seconds": io_seconds, "managed_bytes": self.manager.managed_bytes})
        estimate = self.estimate_load_seconds(next(iter(self._scheduled), "")) if self._scheduled else 0.0
        if estimate and io_seconds:
            self.prediction_errors.append(io_seconds - estimate)

    def budget_changed(self, budget_bytes: int) -> None:
        """Reduce speculative prefetching when the new budget leaves little slack."""
        if self.manager.managed_bytes + self.manager.reserved_bytes >= budget_bytes:
            self.prefetcher.cancel()
            self.prefetcher.depth = 0
        else:
            self.prefetcher.depth = min(getattr(self.prefetcher, "_configured_depth", self.lookahead), self.lookahead)

    def evict_expired(self, position: int) -> None:
        if not self.enabled:
            return
        for tensor_id, lifetime in self.graph.lifetimes.items():
            if lifetime.reusable_weight and lifetime.last_use <= position:
                record = self.manager.records.get(tensor_id)
                if record and record.resident and not record.pin_count:
                    self.manager.offload(tensor_id)

    def export_json(self, path: str) -> None:
        payload = {"lookahead": self.lookahead, "enabled": self.enabled,
                   "decisions": [asdict(item) for item in self.decisions],
                   "timeline": self.timeline,
                   "metrics": {"scheduling_overhead_seconds": self.scheduling_overhead_seconds,
                               "prediction_error_seconds": self.prediction_errors,
                               "missed_deadlines": self.missed_deadlines,
                               "io_wait_seconds": self.io_wait_seconds,
                               "useful_prefetches": self.useful_prefetches}}
        Path(path).write_text(json.dumps(payload, indent=2) + "\n")
