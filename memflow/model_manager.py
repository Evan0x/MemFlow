"""Local model discovery, lifecycle, and process-wide managed-memory quotas.

Each loaded model owns a complete engine, tensor store, KV pool, and prefix cache.
The coordinator shares a logical managed-memory allowance; it never shares model
weights or KV blocks across model instances.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional


@dataclass(frozen=True)
class ModelConfiguration:
    model_id: str
    architecture: str
    path: Path
    context_length: int
    quota_bytes: Optional[int] = None
    metadata: dict = field(default_factory=dict)


class ModelRegistry:
    """Registry of validated, supported local checkpoints."""

    def __init__(self, models=()):
        self._models: dict[str, ModelConfiguration] = {}
        for model in models:
            self.register(model)

    def register(self, model: ModelConfiguration):
        if model.architecture != "gpt2":
            raise ValueError(f"unsupported model architecture: {model.architecture}")
        if not model.path.is_dir() or model.context_length < 1:
            raise ValueError(f"invalid local model configuration: {model.model_id}")
        if model.quota_bytes is not None and model.quota_bytes < 1:
            raise ValueError("model quota must be positive")
        self._models[model.model_id] = model

    def get(self, model_id: str) -> Optional[ModelConfiguration]:
        return self._models.get(model_id)

    def list(self):
        return list(self._models.values())


class GlobalMemoryCoordinator:
    """Dynamically distribute one managed-memory budget across loaded models."""

    def __init__(self, total_bytes: int, quotas: Optional[dict[str, int]] = None):
        if total_bytes < 1:
            raise ValueError("global memory budget must be positive")
        self.total_bytes = int(total_bytes)
        self._caps = dict(quotas or {})
        self._active: dict[str, int] = {}
        self._allocations: dict[str, int] = {}
        self._lock = threading.RLock()

    def admit(self, key: str, active_delta: int, *, default_cap: Optional[int] = None):
        with self._lock:
            next_active = max(0, self._active.get(key, 0) + active_delta)
            if default_cap is not None:
                self._caps.setdefault(key, int(default_cap))
            if next_active:
                self._active[key] = next_active
            else:
                self._active.pop(key, None)
            self._rebalance()
            return self._allocations.get(key, 0)

    def load(self, key: str, *, default_cap: Optional[int] = None):
        with self._lock:
            self._allocations.setdefault(key, 0)
            if default_cap is not None:
                self._caps.setdefault(key, int(default_cap))
            self._rebalance()
            return self._allocations[key]

    def unload(self, key: str):
        with self._lock:
            if self._active.get(key, 0):
                raise RuntimeError("cannot unload a model with active requests")
            self._allocations.pop(key, None)
            self._active.pop(key, None)
            self._rebalance()

    def _rebalance(self):
        keys = list(self._allocations)
        if not keys:
            return
        weights = {key: max(1, self._active.get(key, 0)) for key in keys}
        caps = {key: max(1, min(self.total_bytes, self._caps.get(key, self.total_bytes))) for key in keys}
        result = {key: 0 for key in keys}
        remaining = self.total_bytes
        open_keys = set(keys)
        while remaining and open_keys:
            weight_sum = sum(weights[key] for key in open_keys)
            spent = 0
            saturated = []
            for key in sorted(open_keys):
                share = max(1, remaining * weights[key] // weight_sum)
                grant = min(share, caps[key] - result[key], remaining - spent)
                if grant > 0:
                    result[key] += grant
                    spent += grant
                if result[key] >= caps[key]:
                    saturated.append(key)
            if spent == 0:
                break
            remaining -= spent
            open_keys.difference_update(saturated)
            if not saturated and remaining:
                for key in sorted(open_keys):
                    if remaining == 0:
                        break
                    if result[key] < caps[key]:
                        result[key] += 1
                        remaining -= 1
        self._allocations = result

    def snapshot(self):
        with self._lock:
            return {"total_bytes": self.total_bytes, "allocated_bytes": sum(self._allocations.values()),
                    "models": {key: {"quota_bytes": quota, "active_requests": self._active.get(key, 0),
                                     "configured_cap_bytes": self._caps.get(key, self.total_bytes)}
                               for key, quota in self._allocations.items()}}


@dataclass
class _ModelInstance:
    key: str
    model_id: str
    engine: object
    batcher: object
    quota_bytes: int
    loaded_at: float
    load_seconds: float
    active_requests: int = 0
    last_used: float = field(default_factory=time.time)


class ModelManager:
    """Lazily load per-model engine instances and evict only idle instances."""

    def __init__(self, registry: ModelRegistry, coordinator: GlobalMemoryCoordinator,
                 loader: Callable, batcher_factory: Callable, *, idle_timeout_seconds: float = 300,
                 eviction_policy: str = "lru"):
        if idle_timeout_seconds < 0:
            raise ValueError("idle timeout cannot be negative")
        if eviction_policy not in {"lru", "lfu"}:
            raise ValueError("model eviction policy must be lru or lfu")
        self.registry, self.coordinator = registry, coordinator
        self.loader, self.batcher_factory = loader, batcher_factory
        self.idle_timeout_seconds = float(idle_timeout_seconds)
        self.eviction_policy = eviction_policy
        self._instances: dict[str, _ModelInstance] = {}
        self._uses: dict[str, int] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._reaper = threading.Thread(target=self._reap_loop, name="memflow-model-reaper", daemon=True)
        self._reaper.start()

    @staticmethod
    def instance_key(model_id: str, runtime: dict):
        return model_id + ":" + json.dumps(runtime, sort_keys=True, separators=(",", ":"))

    def acquire(self, model_id: str, runtime: dict, *, on_event=None):
        config = self.registry.get(model_id)
        if config is None:
            raise ValueError(f"model {model_id!r} is unavailable")
        key = self.instance_key(model_id, runtime)
        requested_cap = int(runtime.get("budget_bytes", self.coordinator.total_bytes))
        configured_cap = min(config.quota_bytes or self.coordinator.total_bytes, requested_cap)
        with self._lock:
            if self._closed:
                raise RuntimeError("model manager is shutting down")
            instance = self._instances.get(key)
            created = instance is None
            if instance is None:
                quota = self.coordinator.load(key, default_cap=configured_cap)
                started = time.perf_counter()
                try:
                    engine = self.loader(config, runtime, quota, on_event)
                    batcher = self.batcher_factory(engine)
                except Exception:
                    self.coordinator.unload(key)
                    raise
                instance = _ModelInstance(key, model_id, engine, batcher, quota,
                                          time.time(), time.perf_counter() - started)
                self._instances[key] = instance
            else:
                self._rebalance_locked()
            next_quota = self.coordinator.admit(key, 1, default_cap=configured_cap)
            if next_quota < 1 or not self._apply_quotas_locked():
                self.coordinator.admit(key, -1)
                self._apply_quotas_locked()
                if created and instance.active_requests == 0:
                    self._unload_locked(key)
                raise MemoryError("global model memory quota cannot admit this request")
            instance.active_requests += 1
            instance.last_used = time.time()
            self._uses[key] = self._uses.get(key, 0) + 1
            return instance

    def release(self, instance: _ModelInstance):
        with self._lock:
            current = self._instances.get(instance.key)
            if current is not instance:
                return
            current.active_requests = max(0, current.active_requests - 1)
            current.last_used = time.time()
            self.coordinator.admit(instance.key, -1)
            self._apply_quotas_locked()

    def _apply_quotas_locked(self):
        quotas = self.coordinator.snapshot()["models"]
        for key, instance in self._instances.items():
            quota = quotas.get(key, {}).get("quota_bytes", 0)
            memory = instance.engine.adapter.memory_manager
            if quota < 1 or not memory.set_budget(quota):
                return False
            instance.quota_bytes = quota
        return True

    def _rebalance_locked(self):
        for instance in self._instances.values():
            self.coordinator.load(instance.key)
        self._apply_quotas_locked()

    def batch_engine(self, engine):
        with self._lock:
            for instance in self._instances.values():
                if instance.engine is engine:
                    return instance.batcher
        return None

    def get_instance(self, model_id: str, runtime: dict):
        key = self.instance_key(model_id, runtime)
        with self._lock:
            return self._instances.get(key)

    def admission_capacity(self, model_id: str, runtime: dict):
        config = self.registry.get(model_id)
        if config is None:
            return 0
        key = self.instance_key(model_id, runtime)
        with self._lock:
            instance = self._instances.get(key)
            if instance is not None:
                return instance.quota_bytes
            return min(self.coordinator.total_bytes, config.quota_bytes or self.coordinator.total_bytes,
                       int(runtime.get("budget_bytes", self.coordinator.total_bytes)))

    def _unload_locked(self, key):
        instance = self._instances.get(key)
        if instance is None:
            return False
        if instance.active_requests:
            raise RuntimeError("cannot unload a model with active requests")
        self._instances.pop(key)
        try:
            instance.engine.close()
        finally:
            self.coordinator.unload(key)
        return True

    def unload(self, model_id: str):
        with self._lock:
            matches = [key for key, item in self._instances.items() if item.model_id == model_id]
            if any(self._instances[key].active_requests for key in matches):
                raise RuntimeError("cannot unload a model with active requests")
            for key in matches:
                self._unload_locked(key)
            self._apply_quotas_locked()
            return len(matches)

    def _reap_loop(self):
        while not self._closed:
            time.sleep(min(5.0, max(0.25, self.idle_timeout_seconds / 4 or 0.25)))
            now = time.time()
            with self._lock:
                candidates = [item for item in self._instances.values()
                              if not item.active_requests and now - item.last_used >= self.idle_timeout_seconds]
                if self.eviction_policy == "lru":
                    candidates.sort(key=lambda item: item.last_used)
                else:
                    candidates.sort(key=lambda item: (self._uses.get(item.key, 0), item.last_used))
                if candidates and not candidates[0].active_requests:
                    self._unload_locked(candidates[0].key)
                self._apply_quotas_locked()

    def snapshot(self):
        with self._lock:
            allocation = self.coordinator.snapshot()
            by_key = allocation["models"]
            loaded = {key: {"model_id": item.model_id, "available": True,
                            "memory_usage_bytes": (item.engine.adapter.memory_manager.managed_bytes +
                                (item.engine.adapter.memory_manager.kv_pool.resident_bytes
                                 if item.engine.adapter.memory_manager.kv_pool else 0) +
                                item.engine.adapter.memory_manager.reserved_bytes),
                            "weight_resident_bytes": item.engine.adapter.memory_manager.managed_bytes,
                            "kv_resident_bytes": (item.engine.adapter.memory_manager.kv_pool.resident_bytes
                                if item.engine.adapter.memory_manager.kv_pool else 0),
                            "temporary_reservations_bytes": item.engine.adapter.memory_manager.reserved_bytes,
                            "quota_bytes": item.quota_bytes, "active_requests": item.active_requests,
                            "load_latency_seconds": item.load_seconds, "loaded_at": item.loaded_at,
                            "idle_seconds": max(0.0, time.time() - item.last_used),
                            "configured_cap_bytes": by_key.get(key, {}).get("configured_cap_bytes"),
                            "batching": item.batcher.snapshot(),
                            "kv_pool": (item.engine.adapter.memory_manager.kv_pool.snapshot()
                                        if item.engine.adapter.memory_manager.kv_pool else None),
                            "prefix_cache": (item.engine.prefix_cache.snapshot()
                                             if item.engine.prefix_cache else None),
                            "sessions": item.engine.sessions()}
                      for key, item in self._instances.items()}
            registered = [{"model_id": item.model_id, "architecture": item.architecture,
                           "available": item.path.is_dir(), "path": str(item.path),
                           "context_length": item.context_length, "configured_quota_bytes": item.quota_bytes,
                           "loaded_instances": sum(instance.model_id == item.model_id
                                                    for instance in self._instances.values())}
                          for item in self.registry.list()]
            return {"global_memory": allocation, "loaded_models": loaded,
                    "registered_models": registered,
                    "idle_timeout_seconds": self.idle_timeout_seconds,
                    "eviction_policy": self.eviction_policy}

    def close(self):
        with self._lock:
            self._closed = True
            active = [item.model_id for item in self._instances.values() if item.active_requests]
            if active:
                raise RuntimeError(f"cannot close model manager with active requests: {active}")
            for key in list(self._instances):
                self._unload_locked(key)
        if threading.current_thread() is not self._reaper:
            self._reaper.join(timeout=2)
