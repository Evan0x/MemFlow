"""Unified orchestration of the existing GPT-2 components."""

import tempfile
import time
import uuid
import hashlib
import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event, RLock
from typing import Callable, Optional

import psutil
import torch

from .accounting import SharedMemoryAccounting
from .config import EngineConfig
from .device import mps_available
from .gpt2 import GPT2Adapter
from .memory_budget import DynamicBudgetController
from .storage import TensorStorage
from .session import InferenceSession
from .prefix_cache import PrefixCacheManager


@dataclass(frozen=True)
class EngineEvent:
    timestamp: float
    session_id: str
    event: str
    details: dict

    def to_dict(self):
        return asdict(self)


class MemFlowEngine:
    """Own one model and shared weights; session forward passes are cooperative."""

    def __init__(self, config: Optional[EngineConfig] = None, on_event: Optional[Callable] = None,
                 stop_event: Optional[Event] = None):
        self.config = config or EngineConfig()
        self.on_event = on_event
        self.session_id = uuid.uuid4().hex
        self._lock = RLock()
        self._execution_lock = RLock()
        self._sessions = {}
        self._stop = stop_event if stop_event is not None else Event()
        self._external_stop = stop_event is not None
        self._events = deque(maxlen=512)
        self._state = "idle"
        self._adapter = None
        self._tokenizer = None
        self._temporary_storage = None
        self._accounting = None
        self._controller = None
        self.prefix_cache = None
        self._prefix_identity = None
        self._last_metrics = None
        self._started_at = None

    @property
    def adapter(self):
        return self._adapter

    @property
    def state(self):
        with self._lock:
            return self._state

    def _emit(self, event, **details):
        item = EngineEvent(time.time(), self.session_id, event, details).to_dict()
        with self._lock:
            self._events.append(item)
        if self.on_event is not None:
            try:
                self.on_event(item)
            except Exception:
                pass  # Telemetry consumers must not interrupt inference or cleanup.

    def events(self):
        with self._lock:
            return list(self._events)

    def initialize(self, model_id: str = "gpt2", *, tokenizer=None, storage=None,
                   local_files_only: bool = False):
        with self._lock:
            if self._state not in {"idle", "closed"}:
                raise RuntimeError("engine already initialized; close it before loading another model")
            self._state = "loading"
            if not self._external_stop:
                self._stop.clear()
        self._emit("model_loading", model_id=model_id)
        try:
            if self.config.device == "mps" and not mps_available():
                raise RuntimeError("Apple MPS is unavailable; select 'cpu' or 'auto'")
            if tokenizer is None:
                try:
                    from transformers import AutoTokenizer
                except ImportError as exc:
                    raise ImportError("GPT-2 inference requires: pip install 'memflow[gpt2]'") from exc
                tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
            if storage is None:
                temporary = tempfile.TemporaryDirectory(prefix="memflow-engine-")
                self._temporary_storage = temporary
                storage = TensorStorage(temporary.name)
            config = self.config
            adapter = GPT2Adapter.from_pretrained(
                model_id, storage=storage, budget_bytes=config.budget_bytes,
                policy=config.policy, prefetch_depth=config.prefetch_depth if config.prefetch_enabled else 0,
                use_kv_cache=config.kv_cache, kv_block_size=config.kv_block_size,
                kv_budget_bytes=config.kv_budget_bytes,
                quantization_policy=config.effective_quantization, device=config.device)
            self._adapter = adapter
            if config.prefix_cache_enabled:
                checkpoint = Path(adapter._checkpoint)
                digest = hashlib.sha256()
                with checkpoint.open("rb") as source:
                    for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
                        digest.update(chunk)
                model_config = hashlib.sha256(json.dumps(adapter.config.to_dict(), sort_keys=True, default=str).encode()).hexdigest()
                self._prefix_identity = (str(checkpoint.resolve()), digest.hexdigest(), model_config,
                                         config.effective_quantization, str(adapter.computation_dtype),
                                         adapter.backend.name, config.kv_block_size, "absolute-position-zero", "all-valid-mask")
                self.prefix_cache = PrefixCacheManager(self._prefix_identity, config.kv_block_size,
                                                       adapter._blocks, config.prefix_cache_capacity_bytes,
                                                       pool=adapter.memory_manager.kv_pool)
            adapter.scheduler.lookahead = config.scheduling_lookahead
            adapter.scheduler.enabled = config.predictive_scheduling
            adapter._prefetcher.enabled = config.prefetch_enabled
            adapter._prefetcher.depth = config.prefetch_depth if config.prefetch_enabled else 0
            if config.dynamic_budget:
                self._controller = DynamicBudgetController(
                    adapter.memory_manager,
                    config.min_budget_bytes or max(1, config.budget_bytes // 2),
                    config.max_budget_bytes or config.budget_bytes * 2,
                    initial_bytes=config.budget_bytes,
                    cooldown_seconds=config.budget_cooldown_seconds,
                    smoothing=config.budget_smoothing)
            self._accounting = SharedMemoryAccounting(adapter.memory_manager, adapter.kv_cache)
            self._tokenizer = tokenizer
            with self._lock:
                self._state = "ready"
            self._emit("model_ready", model_id=model_id, device=adapter.backend.name)
            return self
        except Exception as exc:
            with self._lock:
                self._state = "error"
            self._emit("error", message=str(exc))
            self.close()
            raise

    def generate(self, prompt: str, max_new_tokens: int = 20, *, temperature: float = 1.0,
                 top_k: int = 0, top_p: float = 1.0, seed: Optional[int] = None,
                 on_token: Optional[Callable] = None):
        if not prompt.strip():
            raise ValueError("prompt must contain non-whitespace text")
        if self._tokenizer is None:
            raise RuntimeError("initialize a model before generation")
        inputs = self._tokenizer(prompt, return_tensors="pt")["input_ids"]
        self._validate_context(inputs, max_new_tokens)
        output, metrics = self.generate_ids(inputs, max_new_tokens, temperature=temperature,
                                            top_k=top_k, top_p=top_p, seed=seed, on_token=on_token)
        return self._tokenizer.decode(output[0], skip_special_tokens=True), metrics

    def generate_ids(self, input_ids, max_new_tokens: int = 20, *, attention_mask=None,
                     temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                     seed: Optional[int] = None, on_token: Optional[Callable] = None):
        self._validate_context(input_ids, max_new_tokens)
        with self._lock:
            if self._state != "ready" or self._sessions:
                raise RuntimeError("engine must be ready before generation")
            self._state = "running"
            self._started_at = time.perf_counter()
            if not self._external_stop:
                self._stop.clear()
        adapter = self._adapter
        if adapter.kv_cache is not None:
            adapter.kv_cache.clear()
        self._emit("generation_started", max_new_tokens=max_new_tokens)

        def token_callback(token_id, count, elapsed, first):
            if self._controller is not None:
                previous = adapter.memory_manager.budget_bytes
                pressure = self._controller.update(adapter.scheduler)
                current = adapter.memory_manager.budget_bytes
                if current != previous:
                    self._emit("budget_changed", previous_bytes=previous, budget_bytes=current,
                               available_system_bytes=pressure.available_bytes)
            self._emit("token_generated", token_id=token_id, token_index=count,
                       elapsed_seconds=elapsed, time_to_first_token=first)
            if on_token is not None:
                on_token(token_id, count, elapsed, first)

        try:
            with self._execution_lock:
                output, metrics = adapter.generate(input_ids, max_new_tokens, attention_mask=attention_mask,
                                                   stop_event=self._stop, temperature=temperature,
                                                   top_k=top_k, top_p=top_p, seed=seed, on_token=token_callback,
                                                   prefix_cache=self.prefix_cache,
                                                   prefix_identity=self._prefix_identity)
            self._last_metrics = metrics
            with self._lock:
                self._state = "cancelled" if self._stop.is_set() else "ready"
            self._emit("generation_finished", generated_tokens=output.shape[1] - input_ids.shape[1],
                       cancelled=self._stop.is_set())
            return output, metrics
        except Exception as exc:
            with self._lock:
                self._state = "error"
            self._emit("error", message=str(exc))
            raise

    def _validate_context(self, input_ids, max_new_tokens):
        if self._adapter is None:
            raise RuntimeError("initialize a model before generation")
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must be a non-empty [batch, sequence] tensor")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        context = int(getattr(self._adapter.config, "n_positions", 1024))
        if input_ids.shape[1] + max_new_tokens > context:
            raise ValueError(f"prompt plus requested tokens exceed GPT-2 context length ({context})")

    def create_session(self, input_ids, max_new_tokens: int = 20, **kwargs) -> InferenceSession:
        """Register an isolated incremental session over the loaded model."""
        with self._lock:
            if self._state != "ready":
                raise RuntimeError("engine must be ready before creating a session")
            if kwargs.get("session_id") in self._sessions:
                raise ValueError("duplicate session ID")
            session = InferenceSession(self, input_ids, max_new_tokens, **kwargs)
            self._sessions[session.session_id] = session
        self._emit("session_created", request_id=session.session_id)
        return session

    def _remove_session(self, session_id):
        with self._lock:
            self._sessions.pop(session_id, None)
        self._emit("session_closed", request_id=session_id)

    def sessions(self):
        with self._lock:
            sessions = list(self._sessions.values())
        return [session.snapshot() for session in sessions]

    def stop(self):
        self._stop.set()
        with self._lock:
            sessions = list(self._sessions.values())
        for session in sessions:
            session.stop_event.set()
        self._emit("stop_requested")

    def configuration(self):
        return self.config.to_dict()

    def clear_prefix_cache(self):
        with self._execution_lock:
            if self.prefix_cache is not None:
                self.prefix_cache.clear()

    def execution_state(self):
        adapter = self._adapter
        return {"state": self.state, "session_id": self.session_id,
                "sessions": self.sessions(),
                "plan": adapter.execution_graph.to_dict() if adapter else None,
                "schedule": {"decisions": [asdict(item) for item in adapter.scheduler.decisions[-256:]],
                             "timeline": list(adapter.scheduler.timeline[-256:])} if adapter else None}

    def memory_snapshot(self):
        return self._accounting.snapshot().to_dict() if self._accounting else None

    def metrics_snapshot(self):
        adapter = self._adapter
        if adapter is None:
            return {"state": self.state, "session_id": self.session_id, "process_rss_bytes": psutil.Process().memory_info().rss,
                    "memory": None, "performance": None}
        manager = adapter.memory_manager
        hits, misses = manager.cache_hits, manager.cache_misses
        device = adapter.backend.memory()
        scheduler = adapter.scheduler
        last_metrics = self._last_metrics if not self._sessions else None
        return {"state": self.state, "session_id": self.session_id,
                "sessions": self.sessions(),
                "process_rss_bytes": psutil.Process().memory_info().rss,
                "memory": self.memory_snapshot(),
                "kv_pool": manager.kv_pool.snapshot() if manager.kv_pool else None,
                "prefix_cache": self.prefix_cache.snapshot() if self.prefix_cache else None,
                "performance": {"cache_hits": hits, "cache_misses": misses,
                                "cache_hit_rate": hits / (hits + misses) if hits + misses else None,
                                "eviction_count": manager.eviction_count,
                                "logical_bytes_read": adapter.storage.stats.bytes_read,
                                "logical_bytes_written": adapter.storage.stats.bytes_written,
                                "io_wait_seconds": scheduler.io_wait_seconds,
                                "missed_deadlines": scheduler.missed_deadlines,
                                "prefetch_hits": adapter._prefetcher.stats.prefetch_hits,
                                "prefetch_bytes_loaded": adapter._prefetcher.stats.bytes_loaded,
                                "kv_assembly_bytes_total": adapter.kv_assembly_bytes_total,
                                "kv_assembly_peak_bytes": adapter.kv_assembly_peak_bytes,
                                "kv_assembly_seconds": adapter.kv_assembly_seconds,
                                "quantization_dequantization_seconds": adapter.quantization.dequantization_seconds,
                                "quantization_temporary_bytes": adapter.quantization.temporary_dequantization_bytes,
                                "quantization_peak_temporary_bytes": adapter.quantization.peak_temporary_dequantization_bytes,
                                "budget_history": list(self._controller.history[-256:]) if self._controller else [],
                                "time_to_first_token_seconds": last_metrics.time_to_first_token if last_metrics else None,
                                "tokens_per_second": last_metrics.tokens_per_second if last_metrics else None,
                                "mps_allocated_bytes": device.allocated_bytes,
                                "mps_driver_allocated_bytes": device.driver_allocated_bytes}}

    def close(self):
        with self._execution_lock:
            with self._lock:
                sessions = list(self._sessions.values())
            for session in sessions:
                session.stop_event.set()
                session.close()
            self.clear_prefix_cache()
            with self._lock:
                if self._state in {"loading", "running"}:
                    raise RuntimeError("wait for model loading or generation to finish before closing the engine")
                adapter = self._adapter
                self._adapter = None
                self._accounting = None
                self._controller = None
                self.prefix_cache = None
                self._prefix_identity = None
                self._tokenizer = None
                self._state = "closed"
        if adapter is not None:
            adapter.close()
            if adapter.kv_cache is not None:
                adapter.kv_cache.clear()
                adapter.memory_manager.detach_kv_cache(adapter.kv_cache)
        if self._temporary_storage is not None:
            self._temporary_storage.cleanup()
            self._temporary_storage = None
        self._emit("closed")

    def shutdown(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
