"""System memory pressure monitoring and dynamic cache budgets."""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import psutil


@dataclass(frozen=True)
class MemoryPressure:
    timestamp: float
    available_bytes: int
    total_bytes: int
    process_rss_bytes: int
    managed_bytes: int
    reserved_bytes: int
    available_ratio: float
    allocation_pressure: float
    mps_driver_allocated_bytes: Optional[int] = None


class MemoryPressureMonitor:
    """Read portable psutil metrics, including macOS virtual-memory data."""

    def __init__(self, manager):
        self.manager = manager

    def sample(self) -> MemoryPressure:
        virtual = psutil.virtual_memory()
        rss = psutil.Process().memory_info().rss
        mps_driver = self.manager.backend.memory().driver_allocated_bytes
        available_ratio = virtual.available / max(virtual.total, 1)
        allocation_pressure = max(1.0 - available_ratio,
                                 (max(rss, mps_driver or 0) + self.manager.reserved_bytes) / max(virtual.total, 1))
        return MemoryPressure(time.time(), virtual.available, virtual.total, rss,
                              self.manager.managed_bytes, self.manager.reserved_bytes,
                              available_ratio, allocation_pressure, mps_driver)


class DynamicBudgetController:
    """Smooth and hysteretic controller for fixed or adaptive cache capacity."""

    def __init__(self, manager, minimum_bytes: int, maximum_bytes: int,
                 initial_bytes: Optional[int] = None, mode: str = "adaptive",
                 cooldown_seconds: float = 5.0, smoothing: float = 0.25,
                 low_available_ratio: float = 0.15, high_available_ratio: float = 0.35):
        if not (0 < minimum_bytes <= maximum_bytes):
            raise ValueError("minimum_bytes must be positive and <= maximum_bytes")
        if mode not in {"fixed", "adaptive"}:
            raise ValueError("mode must be 'fixed' or 'adaptive'")
        if not 0 < smoothing <= 1 or cooldown_seconds < 0:
            raise ValueError("smoothing must be in (0, 1] and cooldown non-negative")
        self.manager = manager
        self.minimum_bytes, self.maximum_bytes = minimum_bytes, maximum_bytes
        self.mode = mode
        self.cooldown_seconds = cooldown_seconds
        self.smoothing = smoothing
        self.low_available_ratio, self.high_available_ratio = low_available_ratio, high_available_ratio
        self.monitor = MemoryPressureMonitor(manager)
        self.smoothed_available_ratio: Optional[float] = None
        self.last_change = 0.0
        self.history = []
        target = initial_bytes if initial_bytes is not None else manager.budget_bytes
        if not minimum_bytes <= target <= maximum_bytes:
            raise ValueError("initial_bytes must be within minimum_bytes and maximum_bytes")
        manager.set_budget(target)

    def update(self, scheduler=None) -> MemoryPressure:
        pressure = self.monitor.sample()
        observed_ratio = min(pressure.available_ratio, max(0.0, 1.0 - pressure.allocation_pressure))
        if self.smoothed_available_ratio is None:
            self.smoothed_available_ratio = observed_ratio
        else:
            a = self.smoothing
            self.smoothed_available_ratio = a * observed_ratio + (1 - a) * self.smoothed_available_ratio
        old = self.manager.budget_bytes
        target = old
        reason = "fixed_mode" if self.mode == "fixed" else "within_hysteresis"
        now = time.monotonic()
        if self.mode == "adaptive" and now - self.last_change >= self.cooldown_seconds:
            if self.smoothed_available_ratio < self.low_available_ratio:
                target = max(self.minimum_bytes, int(old * 0.75)); reason = "low_available_memory"
            elif self.smoothed_available_ratio > self.high_available_ratio and old < self.maximum_bytes:
                target = min(self.maximum_bytes, int(old * 1.25)); reason = "memory_available"
        changed = target != old
        if changed:
            applied = self.manager.set_budget(target)
            if scheduler is not None and hasattr(scheduler, "budget_changed"):
                scheduler.budget_changed(self.manager.budget_bytes)
            self.last_change = now
            reason += ":applied" if applied else ":pinned_or_reserved"
        entry = asdict(pressure) | {"budget_bytes": self.manager.budget_bytes, "reason": reason}
        self.history.append(entry)
        return pressure

    def export_json(self, path: str) -> None:
        Path(path).write_text(json.dumps({"mode": self.mode, "minimum_bytes": self.minimum_bytes,
                                          "maximum_bytes": self.maximum_bytes, "history": self.history}, indent=2) + "\n")
