"""Local FastAPI API for MemFlow sessions and telemetry."""

import asyncio
import json
import logging
import os
import hmac
import platform
import secrets
import time
import uuid
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event, Lock, RLock, Timer
from typing import Optional

from .settings import ApiSettings

import psutil
from ..device import DeviceBackend, mps_available
from ..config import EngineConfig, PROFILES
from ..engine import MemFlowEngine
from ..batching import ContinuousBatchingEngine
from ..request_manager import InferenceRequest, RequestManager

from .models import available_models
from ..model_manager import GlobalMemoryCoordinator, ModelConfiguration, ModelManager, ModelRegistry
from .openai_schemas import CompletionRequest
from .benchmarks import benchmark_payload
from .schemas import (ConfigCapabilitiesResponse, ConfigFieldCapability, ConfigResponse, ConfigUpdate,
                      InferenceStart, ModelsResponse, SessionResponse, StatusResponse, SystemResponse,
                      TelemetryResponse, Metric)
from .schemas import RequestCancelResponse, RequestListResponse, RequestResponse, RequestSubmission, RequestSchedulingUpdate


class _State:
    def __init__(self):
        self.lock = RLock()
        self.config = {"model": "gpt2", **EngineConfig().to_dict(), "telemetry_interval_seconds": 1.0}
        self.session_id: Optional[str] = None
        self.status = "idle"
        self.future: Optional[Future] = None
        self.stop_event: Optional[Event] = None
        self.adapter = None
        self.engine = None
        self.last_engine_snapshot = None
        self.metrics = {}
        self.session = None
        self.next_event_id = 0
        self.execution_plan = None
        self.schedule_snapshot = None
        self.timeline_snapshot = []
        self.events = deque(maxlen=512)
        self.subscribers = set()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="memflow-api")
        self.execution_lock = Lock()
        self.request_manager = None
        self.request_engine = None
        self.request_engine_identity = None
        self.batching_engine = None
        self.model_registry = None
        self.model_manager = None
        self.request_owners = {}
        self.closed = False
        self.timeout_timer = None


def _now():
    return time.time()


def _metric(value, unit, available=True, reason=None):
    return Metric(value=value, unit=unit, available=available, reason=reason)


def create_app(max_queue_capacity=None):
    try:
        from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import StreamingResponse
    except ImportError as exc:
        raise ImportError("API dependencies unavailable; install with: python -m pip install -e '.[api]'") from exc
    state = _State()
    settings = ApiSettings.from_env()
    logger = logging.getLogger("memflow.api")
    rate_windows = {}
    rate_lock = Lock()

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            with state.lock:
                if state.stop_event is not None:
                    state.stop_event.set()
                if state.engine is not None:
                    state.engine.stop()
            if state.request_manager is not None:
                await asyncio.to_thread(state.request_manager.close, True)
            await asyncio.to_thread(state.executor.shutdown, wait=True, cancel_futures=True)
            if state.model_manager is not None:
                await asyncio.to_thread(state.model_manager.close)
            state.closed = True

    app = FastAPI(title="MemFlow API", version="0.3.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                       allow_credentials=True, allow_methods=["GET", "POST", "OPTIONS"],
                       allow_headers=["Authorization", "Content-Type", "X-Request-ID"])

    @app.middleware("http")
    async def request_guard(request, call_next):
        started = time.perf_counter()
        owner = request.cookies.get("memflow_owner")
        if not owner or len(owner) > 64:
            owner = secrets.token_urlsafe(32)
        request.state.owner_id = owner
        limited_paths = {"/api/requests", "/api/inference/start", "/v1/completions", "/v1/chat/completions"}
        try:
            content_length = int(request.headers.get("content-length", "0"))
        except ValueError:
            content_length = 1_000_001
        if content_length > 1_000_000:
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail": "request body exceeds 1000000 byte limit"}, status_code=413)
        if request.method == "POST" and request.url.path in limited_paths:
            client = request.client.host if request.client else "unknown"
            key = client
            now = time.monotonic()
            with rate_lock:
                current = rate_windows.get(key)
                if current is None or now - current[0] >= settings.rate_limit_window_seconds:
                    current = (now, 0)
                if current[1] >= settings.rate_limit_requests:
                    from fastapi.responses import JSONResponse
                    retry = max(1, int(settings.rate_limit_window_seconds - (now-current[0])))
                    response = JSONResponse({"detail": "request rate limit exceeded"}, status_code=429,
                                            headers={"Retry-After": str(retry)})
                    response.set_cookie("memflow_owner", owner, httponly=True, samesite="strict", secure=settings.cookie_secure or request.url.scheme == "https", max_age=86400, path="/")
                    return response
                rate_windows[key] = (current[0], current[1] + 1)
                if len(rate_windows) > 10000:
                    cutoff = now - settings.rate_limit_window_seconds
                    for old in [k for k, value in rate_windows.items() if value[0] < cutoff][:5000]:
                        rate_windows.pop(old, None)
        response = await call_next(request)
        response.set_cookie("memflow_owner", owner, httponly=True, samesite="strict",
                            secure=settings.cookie_secure or request.url.scheme == "https", max_age=86400, path="/")
        logger.info("http_request", extra={"method": request.method, "path": request.url.path,
                    "status_code": response.status_code, "duration_seconds": round(time.perf_counter()-started, 6)})
        return response

    def emit(event, session_id=None, **details):
        if settings.public_demo:
            details = {key: value for key, value in details.items() if key not in {"text_delta", "replace_text", "token_id", "prompt", "generated_text", "request"}}
        with state.lock:
            state.next_event_id += 1
            state.events.append({"id": state.next_event_id, "timestamp": _now(), "event": event,
                                 "session_id": session_id or state.session_id, **details})
            if (event.startswith("request_") or event.startswith("engine_") or
                    event in {"batch_iteration", "token_generated", "model_loading", "inference_loaded", "completed",
                              "cancelled", "error", "inference_started", "inference_stop_requested"}):
                for loop, signal in tuple(state.subscribers):
                    try:
                        loop.call_soon_threadsafe(signal.set)
                    except RuntimeError:
                        state.subscribers.discard((loop, signal))

    def session_snapshot():
        with state.lock:
            if state.session is None:
                return None
            snapshot = dict(state.session)
            snapshot["kv_history"] = list(snapshot.get("kv_history", []))
            snapshot["summary"] = dict(snapshot.get("summary", {}))
            snapshot["events"] = [dict(event) for event in state.events
                                  if event.get("session_id") == state.session_id][-80:]
            return snapshot

    def public_model_management():
        result = state.model_manager.snapshot() if state.model_manager else None
        if settings.public_demo and result:
            for descriptor in result.get("registered_models", []):
                descriptor.pop("path", None)
            for instance in result.get("loaded_models", {}).values():
                instance["sessions"] = []
        return result

    def public_scheduling_snapshot():
        snapshot = state.request_manager.scheduling_snapshot()
        if settings.public_demo:
            snapshot = {**snapshot, "decisions": []}
        return snapshot

    def telemetry():
        model_management = public_model_management()
        with state.lock:
            adapter = state.adapter
            engine = state.engine
            rss = psutil.Process().memory_info().rss
            manager = getattr(adapter, "memory_manager", None)
            batching = state.batching_engine.snapshot() if state.batching_engine else None
            request_scheduling = public_scheduling_snapshot()
            kv_caches = manager.kv_caches if manager else ()
            pool_stats = manager.kv_pool.snapshot() if manager and manager.kv_pool else None
            prefix_stats = engine.prefix_cache.snapshot() if engine and engine.prefix_cache else None
            mps = DeviceBackend("mps").memory() if mps_available() else None
            accounting = engine.memory_snapshot() if engine else None
            hits = manager.cache_hits if manager else None
            misses = manager.cache_misses if manager else None
            registry = []
            if manager:
                with manager._lock:
                    registry = [{"tensor_name": tensor_id, "size_bytes": record.metadata.logical_size_bytes,
                                 "dtype": record.storage_dtype or str(record.metadata.dtype),
                                 "resident": record.resident, "device": record.resident_device,
                                 "access_count": record.access_count,
                                 "pinned": record.pin_count > 0} for tensor_id, record in manager.records.items()]
            metrics = {
                "process_rss": _metric(rss, "bytes"),
                "managed_cache": _metric(accounting["managed_resident_bytes"] if accounting else None, "bytes", bool(accounting), "inference not active" if not accounting else None),
                "managed_weight_memory": _metric(manager.managed_bytes if manager else None, "bytes", bool(manager), "inference not active" if not manager else None),
                "managed_cpu_bytes": _metric(accounting["managed_cpu_bytes"] if accounting else None, "bytes", bool(accounting), "inference not active" if not accounting else None),
                "managed_mps_bytes": _metric(accounting["managed_mps_bytes"] if accounting else None, "bytes", bool(accounting), "inference not active" if not accounting else None),
                "mps_available": _metric(int(mps_available()), "boolean"),
                "mps_active": _metric(int(bool(adapter and adapter.backend.name == "mps")), "boolean"),
                "mps_allocated_bytes": _metric(mps.allocated_bytes if mps else None, "bytes", bool(mps and mps.allocated_bytes is not None), "MPS unavailable or metric unsupported" if mps is None or mps.allocated_bytes is None else None),
                "mps_driver_allocated_bytes": _metric(mps.driver_allocated_bytes if mps else None, "bytes", bool(mps and mps.driver_allocated_bytes is not None), "MPS unavailable or metric unsupported" if mps is None or mps.driver_allocated_bytes is None else None),
                "mps_recommended_max_bytes": _metric(mps.recommended_max_bytes if mps else None, "bytes", bool(mps and mps.recommended_max_bytes is not None), "MPS unavailable or metric unsupported" if mps is None or mps.recommended_max_bytes is None else None),
                "current_budget": _metric(accounting["budget_bytes"] if accounting else None, "bytes", bool(accounting), "inference not active" if not accounting else None),
                "in_flight_reservations": _metric(accounting["in_flight_reservations_bytes"] if accounting else None, "bytes", bool(accounting), "inference not active" if not accounting else None),
                "cache_hits": _metric(hits, "count", bool(manager), "inference not active" if not manager else None),
                "cache_misses": _metric(misses, "count", bool(manager), "inference not active" if not manager else None),
                "cache_hit_rate": _metric(hits / (hits + misses) if hits is not None and misses is not None and hits + misses else None, "ratio", bool(manager) and bool(hits is not None and misses is not None and hits + misses), "not enough accesses" if manager else "inference not active"),
                "eviction_count": _metric(manager.eviction_count if manager else None, "count", bool(manager), "inference not active" if not manager else None),
                "prefetch_wait_seconds": _metric(getattr(getattr(adapter, "scheduler", None), "io_wait_seconds", None), "seconds", bool(adapter), "inference not active" if not adapter else None),
                "inference_latency": _metric(state.metrics.get("latency"), "seconds", "latency" in state.metrics, "not available" if "latency" not in state.metrics else None),
                "time_to_first_token": _metric(state.metrics.get("ttft"), "seconds", "ttft" in state.metrics, "first token not generated" if "ttft" not in state.metrics else None),
                "throughput": _metric(state.metrics.get("throughput"), "tokens/second", "throughput" in state.metrics, "not available" if "throughput" not in state.metrics else None),
                "kv_logical": _metric(sum(cache.logical_bytes for cache in kv_caches) if kv_caches else None, "bytes", bool(kv_caches), "KV cache disabled" if not kv_caches else None),
                "kv_resident": _metric(pool_stats["resident_bytes"] if pool_stats else None, "bytes", bool(pool_stats), "KV cache disabled" if not pool_stats else None),
                "kv_offloaded": _metric(sum(cache.offloaded_bytes for cache in kv_caches) if kv_caches else None, "bytes", bool(kv_caches), "KV cache disabled" if not kv_caches else None),
                "kv_pool_resident_bytes": _metric(pool_stats["resident_bytes"] if pool_stats else None, "bytes", bool(pool_stats), "KV pool unavailable" if not pool_stats else None),
                "kv_pool_peak_bytes": _metric(pool_stats["peak_resident_bytes"] if pool_stats else None, "bytes", bool(pool_stats), "KV pool unavailable" if not pool_stats else None),
                "kv_block_utilization": _metric(pool_stats["block_utilization"] if pool_stats else None, "ratio", bool(pool_stats and pool_stats["block_utilization"] is not None), "no active KV blocks" if pool_stats else "KV pool unavailable"),
                "kv_internal_fragmentation": _metric(pool_stats["internal_fragmentation_bytes"] if pool_stats else None, "bytes", bool(pool_stats), "KV pool unavailable" if not pool_stats else None),
                "kv_free_blocks": _metric(pool_stats["free_blocks"] if pool_stats else None, "blocks", bool(pool_stats), "KV pool unavailable" if not pool_stats else None),
                "kv_shared_blocks": _metric(pool_stats["shared_blocks"] if pool_stats else None, "blocks", bool(pool_stats), "KV pool unavailable" if not pool_stats else None),
                "kv_reused_blocks": _metric(pool_stats["reuse_count"] if pool_stats else None, "count", bool(pool_stats), "KV pool unavailable" if not pool_stats else None),
                "kv_copy_on_write_count": _metric(pool_stats["copy_on_write_count"] if pool_stats else None, "count", bool(pool_stats), "KV pool unavailable" if not pool_stats else None),
                "kv_allocation_overhead": _metric(pool_stats["allocation_seconds"] if pool_stats else None, "seconds", bool(pool_stats), "KV pool unavailable" if not pool_stats else None),
                "kv_materialization_live_bytes": _metric(pool_stats["materialization_live_bytes"] if pool_stats else None, "bytes", bool(pool_stats), "KV cache disabled" if not pool_stats else None),
                "kv_materialization_seconds": _metric(sum(cache.materialization_seconds for cache in kv_caches) if kv_caches else None, "seconds", bool(kv_caches), "KV cache disabled" if not kv_caches else None),
                "kv_assembly_peak_bytes": _metric(adapter.kv_assembly_peak_bytes if adapter and kv_caches else None, "bytes", bool(adapter and kv_caches), "KV cache disabled" if not kv_caches else None),
                "kv_assembly_seconds": _metric(adapter.kv_assembly_seconds if adapter and kv_caches else None, "seconds", bool(adapter and kv_caches), "KV cache disabled" if not kv_caches else None),
                "prefix_hit_rate": _metric(prefix_stats["hit_rate"] if prefix_stats else None, "ratio", bool(prefix_stats and prefix_stats["hit_rate"] is not None), "no prefix lookups" if prefix_stats else "prefix cache disabled"),
                "prefix_reused_tokens": _metric(prefix_stats["reused_tokens"] if prefix_stats else None, "tokens", bool(prefix_stats), "prefix cache disabled" if not prefix_stats else None),
                "prefix_avoided_prefill_tokens": _metric(prefix_stats["avoided_prefill_forward_tokens"] if prefix_stats else None, "tokens", bool(prefix_stats), "prefix cache disabled" if not prefix_stats else None),
                "prefix_shared_block_capacity": _metric(prefix_stats["avoided_duplicate_block_capacity_bytes"] if prefix_stats else None, "bytes", bool(prefix_stats), "prefix cache disabled" if not prefix_stats else None),
                "prefix_shared_resident_capacity": _metric(prefix_stats["shared_resident_capacity_avoided_bytes"] if prefix_stats else None, "bytes", bool(prefix_stats and prefix_stats["shared_resident_capacity_avoided_bytes"] is not None), "prefix cache disabled" if not prefix_stats else None),
                "prefix_mean_hit_ttft": _metric(prefix_stats["mean_hit_ttft_seconds"] if prefix_stats else None, "seconds", bool(prefix_stats and prefix_stats["mean_hit_ttft_seconds"] is not None), "no hit samples" if prefix_stats else "prefix cache disabled"),
                "prefix_mean_miss_ttft": _metric(prefix_stats["mean_miss_ttft_seconds"] if prefix_stats else None, "seconds", bool(prefix_stats and prefix_stats["mean_miss_ttft_seconds"] is not None), "no miss samples" if prefix_stats else "prefix cache disabled"),
                "active_request_sessions": _metric(state.request_manager.list(limit=1)["active_count"], "count"),
                "batch_query_utilization": _metric(batching["query_utilization"] if batching else None, "ratio", bool(batching and batching["query_utilization"] is not None), "no batch iterations" if batching else "batch engine not loaded"),
                "batch_context_utilization": _metric(batching["context_utilization"] if batching else None, "ratio", bool(batching and batching["context_utilization"] is not None), "no batch iterations" if batching else "batch engine not loaded"),
                "batch_aggregate_throughput": _metric(batching["aggregate_tokens_per_second"] if batching else None, "tokens/second", bool(batching and batching["aggregate_tokens_per_second"] is not None), "no batch iterations" if batching else "batch engine not loaded"),
                "batch_scheduling_overhead": _metric(batching["scheduling_overhead_seconds"] if batching else None, "seconds", bool(batching), "batch engine not loaded" if not batching else None),
                "batched_forward_calls": _metric(batching["batched_forward_calls"] if batching else None, "count", bool(batching), "batch engine not loaded" if not batching else None),
                "batch_peak_size": _metric(batching["peak_batch_size"] if batching else None, "requests", bool(batching), "batch engine not loaded" if not batching else None),
                "request_queue_wait_mean": _metric(request_scheduling["queue_wait_mean_seconds"], "seconds", request_scheduling["queue_wait_mean_seconds"] is not None, "no admitted requests"),
                "request_preemptions": _metric(request_scheduling["preemptions"], "count"),
                "request_scheduling_overhead": _metric(request_scheduling["scheduling_overhead_seconds"], "seconds"),
                "request_service_fairness": _metric(request_scheduling["active_service_fairness_jain"], "ratio", request_scheduling["active_service_fairness_jain"] is not None, "no active service samples"),
            }
            metrics["managed_committed"] = _metric(accounting["committed_bytes"] if accounting else None, "bytes", bool(accounting), "inference not active" if not accounting else None)
            return TelemetryResponse(timestamp=_now(), session_id=None if settings.public_demo else state.session_id, metrics=metrics,
                                     registry=registry, events=[] if settings.public_demo else list(state.events)[-64:],
                                     kv_pool=pool_stats, prefix_cache=prefix_stats, request_scheduling=request_scheduling,
                                     model_management=model_management,
                                     request_sessions=[] if settings.public_demo else state.request_manager.list(limit=1)["active_sessions"])

    def run_inference(session_id, request, config, model_path, context_length, stop_event):
        adapter = None
        engine = None
        request_started = time.perf_counter()
        try:
            from transformers import AutoTokenizer
            emit("model_loading", session_id)
            tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
            inputs = tokenizer(request.prompt, return_tensors="pt")["input_ids"]
            enforce_limits(request.prompt, int(inputs.shape[1]), request.max_new_tokens)
            if inputs.shape[1] + request.max_new_tokens > context_length:
                raise ValueError(f"prompt plus requested tokens exceed the checkpoint context length ({context_length})")
            if stop_event.is_set():
                with state.lock:
                    state.status = "cancelled"; state.session["status"] = "cancelled"; state.session["updated_at"] = _now()
                    state.session["elapsed_seconds"] = time.perf_counter() - request_started
                    state.session["summary"] = {"generated_tokens": 0, "elapsed_seconds": state.session["elapsed_seconds"],
                                                "time_to_first_token": None, "tokens_per_second": None}
                    emit("cancelled", session_id)
                return
            engine = MemFlowEngine(EngineConfig.from_mapping({key: value for key, value in config.items()
                                                              if key not in {"model", "telemetry_interval_seconds"}}),
                                   stop_event=stop_event,
                                   on_event=lambda item: emit(f"engine_{item['event']}", session_id,
                                                              engine_timestamp=item["timestamp"], **item["details"]))
            engine.initialize(str(model_path), tokenizer=tokenizer, local_files_only=True)
            adapter = engine.adapter
            with state.lock:
                state.engine = engine
                state.adapter = adapter
                state.session["runtime"]["resolved_device"] = adapter.backend.name
                state.session["load_seconds"] = time.perf_counter() - request_started
                state.session["peak_rss_bytes"] = max(state.session.get("peak_rss_bytes") or 0,
                                                      psutil.Process().memory_info().rss)
                state.session["updated_at"] = _now()
                emit("inference_loaded", session_id, load_seconds=state.session["load_seconds"])
            if stop_event.is_set():
                with state.lock:
                    state.status = "cancelled"; state.session["status"] = "cancelled"; state.session["updated_at"] = _now()
                    state.session["elapsed_seconds"] = time.perf_counter() - request_started
                    state.session["summary"] = {"generated_tokens": 0, "elapsed_seconds": state.session["elapsed_seconds"],
                                                "load_seconds": state.session.get("load_seconds"),
                                                "time_to_first_token": None, "tokens_per_second": None}
                    emit("cancelled", session_id)
                return
            generated_ids = []
            previous_text = ""
            previous_read = 0
            previous_prefetch = 0
            previous_evictions = 0

            def on_token(token_id, count, _generation_elapsed, _first):
                nonlocal previous_text, previous_read, previous_prefetch, previous_evictions
                generated_ids.append(token_id)
                decoded = tokenizer.decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                delta = decoded[len(previous_text):] if decoded.startswith(previous_text) else None
                previous_text = decoded
                elapsed = time.perf_counter() - request_started
                manager = adapter.memory_manager
                prefetch_bytes = adapter._prefetcher.stats.bytes_loaded
                storage_bytes = adapter.storage.stats.bytes_read
                evictions = manager.eviction_count
                kv = adapter.kv_cache
                rss = psutil.Process().memory_info().rss
                with state.lock:
                    first = state.metrics.get("ttft", elapsed)
                    throughput = (count - 1) / max(elapsed - first, 1e-9) if count > 1 else None
                    state.metrics.update({"latency": elapsed, "ttft": first, "generated_tokens": count})
                    if throughput is not None:
                        state.metrics["throughput"] = throughput
                    state.session.update({"generated_text": decoded, "generated_tokens": count,
                                          "elapsed_seconds": elapsed, "time_to_first_token": first,
                                          "tokens_per_second": throughput,
                                          "updated_at": _now(),
                                          "peak_rss_bytes": max(state.session.get("peak_rss_bytes") or 0, rss)})
                    if kv is not None:
                        history = state.session["kv_history"]
                        history.append({"timestamp": _now(), "token": count, "logical_bytes": kv.logical_bytes,
                                        "resident_bytes": kv.resident_bytes, "offloaded_bytes": kv.offloaded_bytes})
                        if len(history) > 512:
                            del history[:len(history) - 512]
                    if storage_bytes > previous_read:
                        emit("storage_read", session_id, bytes_read=storage_bytes - previous_read, total_bytes=storage_bytes)
                    if prefetch_bytes > previous_prefetch:
                        emit("prefetch_loaded", session_id, bytes_loaded=prefetch_bytes - previous_prefetch, total_bytes=prefetch_bytes)
                    if evictions > previous_evictions:
                        emit("evicted", session_id, count=evictions - previous_evictions, total_count=evictions)
                    emit("token_generated", session_id, token_index=count, token_id=token_id,
                         text_delta=delta, replace_text=decoded if delta is None else None)
                previous_read, previous_prefetch, previous_evictions = storage_bytes, prefetch_bytes, evictions

            output, _ = engine.generate_ids(inputs, request.max_new_tokens,
                                            temperature=request.temperature, top_k=request.top_k,
                                            top_p=request.top_p, seed=request.seed, on_token=on_token)
            elapsed = time.perf_counter() - request_started
            generated = max(0, output.shape[1] - inputs.shape[1])
            manager = adapter.memory_manager
            kv = adapter.kv_cache
            hits, misses = manager.cache_hits, manager.cache_misses
            device_memory = adapter.backend.memory()
            with state.lock:
                state.metrics["latency"] = elapsed
                state.session["elapsed_seconds"] = elapsed
                state.session["status"] = "cancelled" if stop_event.is_set() else "completed"
                state.session["updated_at"] = _now()
                state.session["summary"] = {
                    "generated_tokens": generated, "elapsed_seconds": elapsed,
                    "load_seconds": state.session.get("load_seconds"),
                    "time_to_first_token": state.session.get("time_to_first_token"),
                    "tokens_per_second": state.session.get("tokens_per_second"),
                    "peak_rss_bytes": state.session.get("peak_rss_bytes"),
                    "peak_managed_bytes": manager.peak_managed_bytes,
                    "managed_total_resident_bytes": engine.memory_snapshot()["managed_resident_bytes"],
                    "cache_hits": hits, "cache_misses": misses,
                    "cache_hit_rate": hits / (hits + misses) if hits + misses else None,
                    "eviction_count": manager.eviction_count,
                    "logical_bytes_read": adapter.storage.stats.bytes_read,
                    "prefetch_bytes_loaded": adapter._prefetcher.stats.bytes_loaded,
                    "kv_logical_bytes": kv.logical_bytes if kv else None,
                    "kv_resident_bytes": kv.resident_bytes if kv else None,
                    "kv_offloaded_bytes": kv.offloaded_bytes if kv else None,
                    "kv_retrieval_seconds": kv.retrieval_seconds if kv else None,
                    "mps_allocated_bytes": device_memory.allocated_bytes,
                    "mps_driver_allocated_bytes": device_memory.driver_allocated_bytes,
                }
                state.execution_plan = adapter.execution_graph.to_dict() if hasattr(adapter, "execution_graph") else None
                state.schedule_snapshot = {"decisions": [getattr(item, "__dict__", item) for item in getattr(adapter.scheduler, "decisions", [])[-256:]],
                                           "metrics": {"missed_deadlines": getattr(adapter.scheduler, "missed_deadlines", 0),
                                                       "io_wait_seconds": getattr(adapter.scheduler, "io_wait_seconds", 0.0)}}
                state.timeline_snapshot = list(adapter.scheduler.timeline[-256:])
                state.status = "cancelled" if stop_event.is_set() else "completed"
                state.last_engine_snapshot = {"configuration": engine.configuration(),
                                              "execution": engine.execution_state(),
                                              "memory": engine.memory_snapshot(),
                                              "metrics": engine.metrics_snapshot(),
                                              "events": engine.events()}
                emit(state.status, session_id, elapsed_seconds=elapsed, generated_tokens=generated)
        except Exception as exc:
            with state.lock:
                state.status = "error"
                state.session["status"] = "error"
                state.session["error"] = str(exc)
                state.session["elapsed_seconds"] = time.perf_counter() - request_started
                state.session["updated_at"] = _now()
                emit("error", session_id, message=str(exc))
        finally:
            if state.timeout_timer is not None:
                state.timeout_timer.cancel()
                state.timeout_timer = None
            try:
                if engine is not None:
                    with state.lock:
                        if state.last_engine_snapshot is None:
                            state.last_engine_snapshot = {"configuration": engine.configuration(),
                                                          "execution": engine.execution_state(),
                                                          "memory": engine.memory_snapshot(),
                                                          "metrics": engine.metrics_snapshot(),
                                                          "events": engine.events()}
                    engine.close()
            finally:
                with state.lock:
                    state.adapter = None
                    state.engine = None

    def create_queued_session(request, manager):
        """Acquire an isolated model instance and a scheduler-managed session."""
        import torch
        parameters = request.generation_parameters
        runtime = parameters["runtime"]
        instance = state.model_manager.acquire(request.model_id, runtime,
            on_event=lambda item: emit(f"engine_{item['event']}",
                item.get("details", {}).get("request_id"),
                engine_timestamp=item["timestamp"], **item["details"]))
        engine = instance.engine
        manager_capacity = engine.adapter.memory_manager.budget_bytes - engine.adapter.memory_manager.reserved_bytes
        if (request.estimated_memory_bytes or 0) > manager_capacity:
            state.model_manager.release(instance)
            raise MemoryError("request estimate exceeds the current managed cache capacity")
        tokenizer = engine._tokenizer
        generated_ids = []
        previous_text = ""

        def on_token(token_id, count, _elapsed, _first):
            nonlocal previous_text
            generated_ids.append(token_id)
            decoded = tokenizer.decode(generated_ids, skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)
            stops = parameters.get("stop") or ()
            matches = [(decoded.find(value), value) for value in stops if value in decoded]
            if matches:
                position, _ = min(matches, key=lambda item: item[0])
                decoded = decoded[:position]
                request.finish_reason = "stop"
                session.state = "Completed"
                session.completed_at = time.time()
            delta = decoded[len(previous_text):] if decoded.startswith(previous_text) else None
            previous_text = decoded
            if count == 1:
                manager.first_token(request.request_id, at=session.first_token_at)
            manager.update_output(request.request_id, text=decoded, generated_tokens=count)
            emit("request_token", request.request_id, request_id=request.request_id,
                 token_index=count, token_id=token_id, text_delta=delta,
                 replace_text=decoded if delta is None else None)

        def release_model_lease():
            state.model_manager.release(instance)
            if instance.active_requests == 0:
                with state.lock:
                    if state.engine is engine:
                        state.engine = None
                        state.adapter = None
                    if state.request_engine is engine:
                        state.request_engine = None
                        state.request_engine_identity = None
                        state.batching_engine = None

        try:
            session = engine.create_session(
                torch.tensor([request.input_tokens], dtype=torch.long),
                parameters["max_new_tokens"], temperature=parameters["temperature"],
                top_k=parameters["top_k"], top_p=parameters["top_p"],
                seed=parameters["seed"], session_id=request.request_id,
                stop_event=request.cancel_event, on_token=on_token,
                on_close=release_model_lease)
        except Exception:
            state.model_manager.release(instance)
            raise
        with state.lock:
            state.session_id = request.request_id
            state.status = "running"
            state.request_engine = engine
            state.request_engine_identity = (request.model_id, tuple(sorted(runtime.items())))
            state.engine = engine
            state.adapter = engine.adapter
            state.batching_engine = instance.batcher
        return session

    def request_event(event, snapshot, details):
        compact = dict(snapshot)
        compact.pop("generated_text", None)
        if event == "session_released" and not state.request_manager.has_requests:
            with state.lock:
                if state.future is None or state.future.done():
                    state.status = "idle"
        emit(f"request_{event}", snapshot["request_id"], request_id=snapshot["request_id"],
             request=compact, **details)

    def _run_legacy_serial(session_id, request, config, model_path, context_length, stop_event):
        with state.execution_lock:
            if state.model_manager is not None:
                for descriptor in state.model_registry.list():
                    state.model_manager.unload(descriptor.model_id)
            with state.lock:
                state.request_engine = None
                state.request_engine_identity = None
                state.batching_engine = None
                if state.engine is not None and state.future is not None:
                    state.engine = None
                    state.adapter = None
            run_inference(session_id, request, config, model_path, context_length, stop_event)

    capacity = max_queue_capacity
    if capacity is None:
        try:
            capacity = settings.queue_capacity
        except ValueError:
            capacity = settings.queue_capacity
    try:
        max_sessions = settings.max_concurrent_requests
    except ValueError:
        max_sessions = settings.max_concurrent_requests
    batch_mode = os.environ.get("MEMFLOW_BATCH_MODE", "continuous").lower()
    if batch_mode not in {"continuous", "static", "sequential"}:
        raise ValueError("MEMFLOW_BATCH_MODE must be continuous, static, or sequential")
    try:
        max_batch_size = settings.max_batch_size
        batch_token_budget = max(1, int(os.environ.get("MEMFLOW_BATCH_TOKEN_BUDGET", "2048")))
        prefill_token_budget = max(1, int(os.environ.get("MEMFLOW_PREFILL_TOKEN_BUDGET", str(batch_token_budget))))
        decode_token_budget = max(1, int(os.environ.get("MEMFLOW_DECODE_TOKEN_BUDGET", str(batch_token_budget))))
    except ValueError as exc:
        raise ValueError("batch size and token budget must be positive integers") from exc
    if batch_mode == "sequential":
        max_sessions = 1
    request_policy = os.environ.get("MEMFLOW_REQUEST_POLICY", "fifo")
    def request_context(requests):
        first = requests[0] if requests else None
        instance = (state.model_manager.get_instance(
            first.model_id, first.generation_parameters.get("runtime", {}))
            if first is not None and state.model_manager is not None else None)
        engine = instance.engine if instance else None
        budget = engine.adapter.memory_manager.budget_bytes if engine and engine.adapter else max(
            (item.generation_parameters.get("runtime", {}).get("budget_bytes", 1) for item in requests), default=1)
        def prefix_lookup(item):
            item_instance = (state.model_manager.get_instance(
                item.model_id, item.generation_parameters.get("runtime", {}))
                if state.model_manager is not None else None)
            if item_instance is None or item_instance.engine.prefix_cache is None:
                return 0
            return item_instance.engine.prefix_cache.preview(item.input_tokens)
        return budget, prefix_lookup
    state.request_manager = RequestManager(lambda request, manager: None,
                                           session_factory=create_queued_session,
                                           max_concurrent_sessions=max_sessions,
                                           max_queue_capacity=max(1, capacity),
                                           on_event=request_event, batch_mode=batch_mode,
                                           scheduling_policy=request_policy, context_provider=request_context,
                                           batch_engine_provider=lambda engine: (
                                               state.model_manager.batch_engine(engine)
                                               if state.model_manager is not None else None))

    def model_catalog():
        descriptors, paths = available_models()
        if settings.public_demo:
            allowed = set(settings.approved_model_ids)
            descriptors = [item for item in descriptors if item["id"] in allowed]
            paths = {key: value for key, value in paths.items() if key in allowed}
        return descriptors, paths

    descriptors, model_paths = model_catalog()
    try:
        global_budget = max(1, int(os.environ.get("MEMFLOW_GLOBAL_MEMORY_BYTES", state.config["budget_bytes"])))
        if settings.public_demo:
            global_budget = min(global_budget, 1024 * 1024 * 1024)
        configured_quotas = json.loads(os.environ.get("MEMFLOW_MODEL_QUOTAS", "{}"))
        if not isinstance(configured_quotas, dict) or any(
                not isinstance(value, int) or value < 1 for value in configured_quotas.values()):
            raise ValueError
        idle_seconds = max(0.0, float(os.environ.get("MEMFLOW_MODEL_IDLE_SECONDS", "300")))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("invalid global model memory or quota environment configuration") from exc
    model_configs = [ModelConfiguration(
        model_id=item["id"], architecture="gpt2", path=model_paths[item["id"]],
        context_length=item["context_length"],
        quota_bytes=configured_quotas.get(item["id"]), metadata=item)
        for item in descriptors if item.get("available") and item["id"] in model_paths]
    state.model_registry = ModelRegistry(model_configs)
    coordinator = GlobalMemoryCoordinator(global_budget, configured_quotas)

    def load_model(config, requested_runtime, quota, on_event):
        from transformers import AutoTokenizer
        model_runtime = dict(requested_runtime)
        model_runtime["budget_bytes"] = min(quota, int(model_runtime.get("budget_bytes", quota)))
        model_runtime["dynamic_budget"] = False
        model_runtime["min_budget_bytes"] = model_runtime["budget_bytes"]
        model_runtime["max_budget_bytes"] = model_runtime["budget_bytes"]
        if model_runtime.get("kv_budget_bytes") is not None:
            model_runtime["kv_budget_bytes"] = min(model_runtime["kv_budget_bytes"], model_runtime["budget_bytes"])
        tokenizer = AutoTokenizer.from_pretrained(str(config.path), local_files_only=True)
        engine = MemFlowEngine(EngineConfig.from_mapping(model_runtime), on_event=on_event)
        try:
            engine.initialize(str(config.path), tokenizer=tokenizer, local_files_only=True)
            return engine
        except Exception:
            engine.close()
            raise

    def make_model_batcher(engine):
        return ContinuousBatchingEngine(
            engine, mode=batch_mode, max_batch_size=max_batch_size,
            token_budget=batch_token_budget, prefill_token_budget=prefill_token_budget,
            decode_token_budget=decode_token_budget,
            request_selector=state.request_manager.order_candidates,
            on_event=lambda details: emit("batch_iteration", request_ids=details["request_ids"],
                                          phase=details["phase"], batch_size=details["batch_size"],
                                          generated_tokens=details["generated_tokens"],
                                          duration_seconds=details["duration_seconds"]))

    state.model_manager = ModelManager(
        state.model_registry, coordinator, load_model, make_model_batcher,
        idle_timeout_seconds=idle_seconds,
        eviction_policy=os.environ.get("MEMFLOW_MODEL_EVICTION_POLICY", "lru").lower())

    def owner_id(request):
        return getattr(request.state, "owner_id", "")

    def own_request(request, request_id, include_prompt=False):
        snapshot = state.request_manager.get(request_id, include_prompt=include_prompt)
        if snapshot is None or (settings.public_demo and state.request_owners.get(request_id) != owner_id(request)):
            return None
        return snapshot

    def public_admin_guard():
        if settings.public_demo:
            raise HTTPException(403, "administrative controls are disabled in public demo mode")

    def enforce_limits(prompt, token_count, generated_tokens=None):
        if len(prompt) > settings.max_prompt_chars:
            raise HTTPException(413, f"prompt exceeds configured limit ({settings.max_prompt_chars} characters)")
        if token_count > settings.max_prompt_tokens:
            raise HTTPException(413, f"prompt exceeds configured limit ({settings.max_prompt_tokens} tokens)")
        if generated_tokens is not None and generated_tokens > settings.max_generated_tokens:
            raise HTTPException(422, f"generated token request exceeds configured limit ({settings.max_generated_tokens})")

    def tokenize_for_request(model_path, prompt):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        return tokenizer(prompt, return_tensors="pt")["input_ids"][0].tolist()

    def local_api_auth(request):
        expected = os.environ.get("MEMFLOW_API_KEY")
        if expected and not hmac.compare_digest(request.headers.get("authorization", ""), f"Bearer {expected}"):
            raise HTTPException(401, "valid local API key required", headers={"WWW-Authenticate": "Bearer"})

    @app.get("/v1/models")
    async def openai_models(request: Request):
        local_api_auth(request)
        descriptors, paths = model_catalog()
        return {"object": "list", "data": [
            {"id": item["id"], "object": "model", "created": int(paths[item["id"]].stat().st_mtime),
             "owned_by": "memflow"}
            for item in descriptors if item["available"]]}

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(request: Request):
        local_api_auth(request)
        raise HTTPException(400, "chat completions are unavailable: local GPT-2 checkpoints have no chat template; use /v1/completions with an explicit prompt")

    @app.post("/v1/completions")
    async def openai_completions(body: CompletionRequest, request: Request):
        local_api_auth(request)
        enforce_limits(body.prompt, 0, body.max_tokens)
        if body.stream_options is not None and not body.stream:
            raise HTTPException(422, "stream_options requires stream=true")
        descriptors, paths = model_catalog()
        model_path = paths.get(body.model)
        if model_path is None:
            raise HTTPException(404, f"model {body.model!r} is not an available local checkpoint; see GET /v1/models")
        descriptor = next(item for item in descriptors if item["id"] == body.model)
        with state.lock:
            if state.future is not None and not state.future.done():
                raise HTTPException(409, "a legacy inference session is running")
            runtime = EngineConfig.from_mapping({key: value for key, value in state.config.items()
                                                 if key not in {"model", "telemetry_interval_seconds"}}).to_dict()
        if settings.public_demo:
            runtime["prefix_cache_enabled"] = False
        try:
            tokens = await asyncio.to_thread(tokenize_for_request, model_path, body.prompt)
        except Exception as exc:
            raise HTTPException(422, "could not tokenize prompt with the local checkpoint") from exc
        enforce_limits(body.prompt, len(tokens), body.max_tokens)
        stops = [body.stop] if isinstance(body.stop, str) else (body.stop or [])
        submitted_at = _now()
        item = InferenceRequest(model_id=body.model, input_tokens=tokens, prompt=body.prompt,
            request_id=f"cmpl-{uuid.uuid4().hex}", created_at=submitted_at,
            generation_parameters={"max_new_tokens": body.max_tokens, "temperature": body.temperature,
                                   "top_k": 0, "top_p": body.top_p, "seed": body.seed,
                                   "stop": stops, "runtime": runtime,
                                   "request_timeout_seconds": settings.request_timeout_seconds})
        try:
            state.request_manager.submit(
                item, admission_check=lambda candidate: estimate_request(candidate, descriptor, runtime, model_path))
        except OverflowError as exc:
            raise HTTPException(429, str(exc)) from exc
        except ValueError as exc:
            message = str(exc)
            raise HTTPException(507 if "capacity" in message else 422, message) from exc
        state.request_owners[item.request_id] = owner_id(request)
        if len(state.request_owners) > 4096:
            state.request_owners.pop(next(iter(state.request_owners)))
        created = int(submitted_at)

        def usage(snapshot):
            completion = snapshot["generated_tokens"]
            prompt = snapshot["input_token_count"]
            return {"prompt_tokens": prompt, "completion_tokens": completion,
                    "total_tokens": prompt + completion}

        def chunk(text, finish_reason=None, usage_value=None):
            return {"id": item.request_id, "object": "text_completion", "created": created,
                    "model": body.model, "choices": [{"text": text, "index": 0,
                    "logprobs": None, "finish_reason": finish_reason}], "usage": usage_value}

        terminal = {"Completed", "Cancelled", "Failed"}
        deadline = time.monotonic() + settings.request_timeout_seconds
        if not body.stream:
            try:
                while True:
                    if await request.is_disconnected():
                        state.request_manager.cancel(item.request_id)
                        return None
                    if time.monotonic() >= deadline:
                        state.request_manager.cancel(item.request_id)
                        raise HTTPException(504, "inference request timed out")
                    snapshot = state.request_manager.get(item.request_id)
                    if snapshot["state"] in terminal:
                        break
                    await asyncio.sleep(0.05)
                if snapshot["state"] != "Completed":
                    message = snapshot["error"] or f"generation {snapshot['state'].lower()}"
                    status = (504 if "timed out" in message.lower() else 507 if snapshot["state"] == "Failed" and
                              any(word in message.lower() for word in ("memory", "capacity", "resource"))
                              else 503 if snapshot["state"] == "Failed" else 499)
                    raise HTTPException(status, message)
                return chunk(snapshot["generated_text"], snapshot["finish_reason"] or "length", usage(snapshot))
            except asyncio.CancelledError:
                state.request_manager.cancel(item.request_id)
                raise

        async def events():
            sent = 0
            hold = max((len(value) for value in stops), default=1) - 1
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    if time.monotonic() >= deadline:
                        state.request_manager.cancel(item.request_id)
                        yield f"data: {json.dumps({'error': {'message': 'inference request timed out', 'type': 'server_error'}})}\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    snapshot = state.request_manager.get(item.request_id)
                    done = snapshot["state"] in terminal
                    visible = snapshot["generated_text"] if done or not hold else snapshot["generated_text"][:-hold]
                    if len(visible) > sent:
                        delta = visible[sent:]
                        sent = len(visible)
                        yield f"data: {json.dumps(chunk(delta), ensure_ascii=False)}\n\n"
                    if done:
                        if snapshot["state"] == "Completed":
                            yield f"data: {json.dumps(chunk('', snapshot['finish_reason'] or 'length'), ensure_ascii=False)}\n\n"
                            if body.stream_options and body.stream_options.get("include_usage"):
                                usage_chunk = chunk("", usage_value=usage(snapshot))
                                usage_chunk["choices"] = []
                                yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"
                        else:
                            error = {"error": {"message": snapshot["error"] or f"generation {snapshot['state'].lower()}",
                                               "type": "server_error"}}
                            yield f"data: {json.dumps(error, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    await asyncio.sleep(0.05)
            finally:
                current = state.request_manager.get(item.request_id)
                if current and current["state"] not in terminal:
                    state.request_manager.cancel(item.request_id)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def estimate_request(request, descriptor, runtime, model_path):
        import json
        model_config = json.loads((model_path / "config.json").read_text())
        sequence = len(request.input_tokens) + int(request.generation_parameters["max_new_tokens"])
        if sequence > batch_token_budget:
            return None, f"request context ({sequence} tokens) exceeds batch token budget ({batch_token_budget})"
        if not runtime["kv_cache"] and (len(request.input_tokens) > prefill_token_budget or sequence > decode_token_budget):
            return None, "prefill/decode token budgets require KV caching for this request length"
        if sequence > int(descriptor["context_length"]):
            return None, f"prompt plus requested tokens exceed the checkpoint context length ({descriptor['context_length']})"
        layers = int(model_config.get("n_layer", 12))
        hidden = int(model_config.get("n_embd", 768))
        # GPT-2 uses float32 computation in the current adapter. Estimate the
        # projected KV history when enabled, otherwise a conservative one-layer
        # activation workspace; this is admission guidance, not a process-RSS cap.
        rounded = ((sequence + runtime["kv_block_size"] - 1) // runtime["kv_block_size"]) * runtime["kv_block_size"]
        estimate = (2 * layers * hidden * rounded * 4 if runtime["kv_cache"]
                    else 8 * hidden * sequence * 4)
        model_quota = state.model_manager.admission_capacity(request.model_id, runtime)
        limit = min(runtime["budget_bytes"], runtime.get("kv_budget_bytes") or runtime["budget_bytes"],
                    model_quota)
        if estimate > limit:
            kind = "projected KV-cache" if runtime["kv_cache"] else "estimated request workspace"
            return estimate, f"{kind} estimate ({estimate} bytes) exceeds model admission capacity ({limit} bytes)"
        return estimate, None

    @app.get("/health/live")
    async def health_live():
        return {"status": "ok"}

    @app.get("/health/ready")
    async def health_ready():
        ready = not state.closed and state.request_manager is not None and state.model_registry is not None and bool(state.model_registry.list())
        if not ready:
            raise HTTPException(503, "inference service is not ready")
        return {"status": "ready", "available_models": len(state.model_registry.list())}

    @app.get("/api/health", response_model=StatusResponse)
    async def health():
        requests = state.request_manager.list(limit=1)
        active = requests.get("active")
        if active is not None and not (state.future is not None and not state.future.done()):
            return StatusResponse(timestamp=_now(), session_id=None if settings.public_demo else active["request_id"], status="running")
        if requests["queued_count"] and state.status == "idle":
            return StatusResponse(timestamp=_now(), session_id=None if settings.public_demo else requests["queued"][0]["request_id"], status="queued")
        if not requests["active_count"] and not (state.future is not None and not state.future.done()):
            return StatusResponse(timestamp=_now(), session_id=None if settings.public_demo else state.session_id, status="idle")
        return StatusResponse(timestamp=_now(), session_id=None if settings.public_demo else state.session_id, status=state.status)

    @app.get("/api/system", response_model=SystemResponse)
    async def system():
        return SystemResponse(timestamp=_now(), system={"platform": platform.platform(), "python": platform.python_version(), "cpu": platform.machine(), "logical_cpus": os.cpu_count(), "memory_bytes": psutil.virtual_memory().total,
                                                       "device_backends": {"cpu": True, "mps": mps_available()}})

    @app.get("/api/models", response_model=ModelsResponse)
    async def models():
        descriptors, _ = model_catalog()
        return ModelsResponse(timestamp=_now(), models=descriptors)

    @app.get("/api/model-management")
    async def model_management():
        return {"timestamp": _now(), **public_model_management()}

    @app.post("/api/models/{model_id}/unload")
    async def unload_model(model_id: str):
        public_admin_guard()
        if state.model_registry.get(model_id) is None:
            raise HTTPException(404, "registered local model not found")
        try:
            unloaded = state.model_manager.unload(model_id)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"timestamp": _now(), "model_id": model_id, "unloaded_instances": unloaded,
                "model_management": state.model_manager.snapshot()}

    @app.get("/api/inference/session", response_model=SessionResponse)
    async def inference_session():
        return SessionResponse(timestamp=_now(), session=None if settings.public_demo else session_snapshot())

    @app.get("/api/requests", response_model=RequestListResponse)
    async def list_requests(request: Request, limit: int = 100):
        if not 1 <= limit <= 512:
            raise HTTPException(422, "limit must be between 1 and 512")
        listing = state.request_manager.list(limit=512 if settings.public_demo else limit)
        if settings.public_demo:
            mine = owner_id(request)
            allowed = lambda item: state.request_owners.get(item["request_id"]) == mine
            listing["requests"] = [item for item in listing["requests"] if allowed(item)][:limit]
            listing["queued"] = [item for item in listing["queued"] if allowed(item)][:limit]
            listing["active_sessions"] = [item for item in listing["active_sessions"] if allowed(item)]
            listing["active"] = next(iter(listing["active_sessions"]), None)
            listing["queued_count"] = len(listing["queued"])
            listing["completed_count"] = sum(item["state"] == "Completed" for item in listing["requests"])
            listing["active_count"] = len(listing["active_sessions"])
        else:
            listing["requests"] = listing["requests"][:limit]
        return RequestListResponse(**listing)

    @app.get("/api/request-scheduling")
    async def get_request_scheduling():
        return {"timestamp": _now(), "scheduling": public_scheduling_snapshot(),
                "batch_token_budget": batch_token_budget,
                "prefill_token_budget": prefill_token_budget,
                "decode_token_budget": decode_token_budget}

    @app.post("/api/request-scheduling")
    async def set_request_scheduling(update: RequestSchedulingUpdate):
        public_admin_guard()
        nonlocal prefill_token_budget, decode_token_budget
        with state.lock:
            if state.request_manager.has_requests or (state.future is not None and not state.future.done()):
                raise HTTPException(409, "change request scheduling only while inference is idle")
            values = update.model_dump(exclude_unset=True)
            if any(value is None for value in values.values()):
                raise HTTPException(422, "request scheduling fields cannot be null")
            try:
                state.request_manager.configure_scheduling(
                    policy=values.get("policy"), coefficients=values.get("coefficients"),
                    max_wait_seconds=values.get("max_wait_seconds"), aging_seconds=values.get("aging_seconds"))
            except (ValueError, RuntimeError) as exc:
                raise HTTPException(422, str(exc)) from exc
            prefill_token_budget = values.get("prefill_token_budget", prefill_token_budget)
            decode_token_budget = values.get("decode_token_budget", decode_token_budget)
            if state.batching_engine is not None:
                state.batching_engine.prefill_token_budget = prefill_token_budget
                state.batching_engine.decode_token_budget = decode_token_budget
        return await get_request_scheduling()

    @app.post("/api/requests", response_model=RequestResponse, status_code=202)
    async def submit_request(body: RequestSubmission, request: Request):
        submitted_at = _now()
        if not body.prompt.strip():
            raise HTTPException(422, "prompt must contain non-whitespace text")
        enforce_limits(body.prompt, 0, body.max_new_tokens)
        if settings.public_demo and body.priority:
            raise HTTPException(422, "priority overrides are disabled in public demo mode")
        descriptors, paths = model_catalog()
        model_path = paths.get(body.model_id)
        if model_path is None:
            raise HTTPException(404, "local GPT-2 checkpoint is unavailable; see GET /api/models")
        descriptor = next(item for item in descriptors if item["id"] == body.model_id)
        with state.lock:
            base = EngineConfig.from_mapping({key: value for key, value in state.config.items()
                                              if key not in {"model", "telemetry_interval_seconds"}})
        try:
            runtime_update = body.runtime.model_dump(exclude_unset=True) if body.runtime else {}
            runtime = base.updated({key: value for key, value in runtime_update.items()
                                    if value is not None}).to_dict()
            if settings.public_demo:
                runtime["prefix_cache_enabled"] = False
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if runtime["device"] == "mps" and not mps_available():
            raise HTTPException(422, "MPS is unavailable; select CPU or auto")
        try:
            tokens = await asyncio.to_thread(tokenize_for_request, model_path, body.prompt)
        except Exception as exc:
            raise HTTPException(422, "could not tokenize request with the local checkpoint") from exc
        enforce_limits(body.prompt, len(tokens), body.max_new_tokens)
        parameters = {"max_new_tokens": body.max_new_tokens, "temperature": body.temperature,
                      "top_k": body.top_k, "top_p": body.top_p, "seed": body.seed,
                      "runtime": runtime}
        queued_request = InferenceRequest(model_id=body.model_id, input_tokens=tokens,
                                          generation_parameters={**parameters, "request_timeout_seconds": settings.request_timeout_seconds}, prompt=body.prompt,
                                          created_at=submitted_at, priority=body.priority)
        try:
            snapshot = state.request_manager.submit(
                queued_request, admission_check=lambda item: estimate_request(item, descriptor, runtime, model_path))
        except OverflowError as exc:
            raise HTTPException(429, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        state.request_owners[snapshot["request_id"]] = owner_id(request)
        if len(state.request_owners) > 4096:
            state.request_owners.pop(next(iter(state.request_owners)))
        return RequestResponse(timestamp=_now(), request=snapshot)

    @app.get("/api/requests/{request_id}", response_model=RequestResponse)
    async def get_request(request_id: str, request: Request):
        snapshot = own_request(request, request_id, include_prompt=True)
        if snapshot is None:
            raise HTTPException(404, "inference request not found")
        return RequestResponse(timestamp=_now(), request=snapshot)

    @app.post("/api/requests/{request_id}/cancel", response_model=RequestCancelResponse)
    async def cancel_request(request_id: str, request: Request):
        before = own_request(request, request_id)
        if before is None:
            raise HTTPException(404, "inference request not found")
        snapshot = state.request_manager.cancel(request_id)
        if snapshot is None:
            raise HTTPException(404, "inference request not found")
        return RequestCancelResponse(timestamp=_now(), request=snapshot,
                                     cancellation_requested=before["state"] not in {"Completed", "Cancelled", "Failed"})

    @app.get("/api/config", response_model=ConfigResponse)
    async def get_config():
        with state.lock:
            return ConfigResponse(timestamp=_now(), config=dict(state.config))

    @app.post("/api/prefix-cache/clear")
    async def clear_prefix_cache():
        public_admin_guard()
        with state.lock:
            engine = state.engine
        if engine is None or engine.prefix_cache is None:
            raise HTTPException(409, "prefix cache is not active")
        await asyncio.to_thread(engine.clear_prefix_cache)
        emit("prefix_cache_cleared")
        return {"timestamp": _now(), "prefix_cache": engine.prefix_cache.snapshot()}

    @app.get("/api/config/capabilities", response_model=ConfigCapabilitiesResponse)
    async def config_capabilities():
        def field(description, **kwargs):
            return ConfigFieldCapability(editable=not settings.public_demo, description=description, **kwargs)
        unavailable = lambda description, reason: ConfigFieldCapability(
            editable=False, description=description, reason=reason)
        return ConfigCapabilitiesResponse(timestamp=_now(), fields={
            "model": unavailable("Saved default model is GPT-2 small.", "Choose another discovered local GPT-2 checkpoint per inference session in the Playground."),
            "profile": field("Preset defaults; changing profile resets other engine settings.", choices=list(PROFILES)),
            "policy": field("Resident weight eviction: FIFO favors age; LRU recency; LFU frequency; Adaptive uses observed cost, frequency, urgency and size.", choices=["fifo", "lru", "lfu", "adaptive"]),
            "budget_bytes": field("Shared managed weight, resident KV, and transfer-reservation capacity in bytes. Activations and runtime overhead are excluded.", minimum=1),
            "prefetch_depth": field("Maximum speculative transfer depth; requires predictive scheduling.", minimum=0, maximum=12),
            "prefetch_enabled": field("Enable background weight loading when capacity can be reserved."),
            "predictive_scheduling": field("Use execution-order lookahead for speculative loading and lifetime decisions."),
            "scheduling_lookahead": field("Number of future graph operations considered by the scheduler.", minimum=0, maximum=12),
            "dynamic_budget": field("Adjust managed capacity from observed system memory pressure; bounded by minimum and maximum."),
            "min_budget_bytes": field("Minimum adaptive managed capacity. Null defaults to half the initial budget.", minimum=1, nullable=True),
            "max_budget_bytes": field("Maximum adaptive managed capacity. Null defaults to twice the initial budget.", minimum=1, nullable=True),
            "budget_cooldown_seconds": field("Minimum time between capacity changes.", minimum=0),
            "budget_smoothing": field("Smoothing coefficient for memory pressure.", minimum=0, maximum=1),
            "kv_cache": field("Retains attention history for incremental generation. Resident KV shares the managed capacity with weights."),
            "kv_block_size": field("Tokens per disk-backed KV block. Smaller blocks reduce transfer granularity but increase metadata and I/O operations.", minimum=1, maximum=1024),
            "kv_budget_bytes": field("Optional upper limit for resident KV blocks within the shared managed capacity.", minimum=1, nullable=True),
            "prefix_cache_enabled": field("Reuse exact-token GPT-2 KV prefixes within one loaded model. Enable only for a trusted single-tenant server."),
            "prefix_cache_capacity_bytes": field("Maximum retained logical KV block capacity for prefix entries; physical residency still shares the managed budget.", minimum=0),
            "quantization": field("Weight storage representation. FP16 and INT8 reduce storage size but may add conversion cost; GPT-2 INT8 keeps embeddings and normalization in FP16.", choices=["fp32", "fp16", "int8"]),
            "quantization_enabled": field("Apply the selected storage representation during checkpoint ingestion."),
            "device": field("Compute on CPU or Apple MPS. Auto selects MPS when available, otherwise CPU. Weight cache and process RSS share unified memory on Apple Silicon.", choices=["cpu", "auto"] + (["mps"] if mps_available() else [])),
            "telemetry_interval_seconds": field("WebSocket sampling interval in seconds.", minimum=0.1, maximum=60, requires_restart=False),
            "adaptive_coefficients": unavailable("Adaptive alpha, beta, gamma, delta and epsilon.", "The GPT-2 API constructs AdaptivePolicy with default coefficients; custom values are not passed through."),
            "kv_policy": unavailable("KV-cache eviction policy.", "The GPT-2 adapter currently uses fixed LRU for KV blocks."),
        })

    @app.post("/api/config", response_model=ConfigResponse)
    async def set_config(request: ConfigUpdate):
        public_admin_guard()
        with state.lock:
            if (state.future is not None and not state.future.done()) or state.request_manager.has_requests:
                raise HTTPException(409, "cannot change configuration during inference")
            updates = request.model_dump(exclude_unset=True)
            if any(value is None for key, value in updates.items() if key not in {"kv_budget_bytes", "min_budget_bytes", "max_budget_bytes"}):
                raise HTTPException(422, "null is only supported for optional budget limits")
            if updates.get("device") == "mps" and not mps_available():
                raise HTTPException(422, "MPS is unavailable; select CPU or auto")
            try:
                base = EngineConfig.from_mapping({key: value for key, value in state.config.items()
                                                  if key not in {"model", "telemetry_interval_seconds"}})
                merged = base.updated({key: value for key, value in updates.items()
                                       if key not in {"model", "telemetry_interval_seconds"}})
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            state.config.update(merged.to_dict())
            if "telemetry_interval_seconds" in updates:
                state.config["telemetry_interval_seconds"] = updates["telemetry_interval_seconds"]
            return ConfigResponse(timestamp=_now(), config=dict(state.config))

    @app.get("/api/metrics", response_model=TelemetryResponse)
    async def metrics(): return telemetry()

    @app.get("/api/memory", response_model=TelemetryResponse)
    async def memory(): return telemetry()

    @app.get("/api/execution")
    async def execution():
        with state.lock:
            adapter = state.adapter
            scheduler = getattr(adapter, "scheduler", None)
            schedule = ({"decisions": [getattr(item, "__dict__", item) for item in scheduler.decisions[-256:]],
                         "metrics": {"missed_deadlines": scheduler.missed_deadlines,
                                     "io_wait_seconds": scheduler.io_wait_seconds}}
                        if scheduler is not None else state.schedule_snapshot)
            return {"timestamp": _now(), "session_id": None if settings.public_demo else state.session_id,
                    "status": state.status,
                    "timeline": [] if settings.public_demo else (list(scheduler.timeline[-256:]) if scheduler is not None else state.timeline_snapshot),
                    "schedule": None if settings.public_demo else schedule,
                    "plan": adapter.execution_graph.to_dict() if adapter is not None and hasattr(adapter, "execution_graph") else state.execution_plan,
                    "events": [] if settings.public_demo else list(state.events)[-256:],
                    "engine_events": [] if settings.public_demo else (state.engine.events() if state.engine is not None else
                    (state.last_engine_snapshot or {}).get("events", []))}

    @app.get("/api/engine")
    async def engine_state():
        with state.lock:
            engine = state.engine
            batching = state.batching_engine
            snapshot = state.last_engine_snapshot or {}
            session_id = state.session_id
            fallback_config = {key: value for key, value in state.config.items()
                               if key not in {"model", "telemetry_interval_seconds"}}
        execution = engine.execution_state() if engine else snapshot.get("execution")
        metrics_snapshot = engine.metrics_snapshot() if engine else snapshot.get("metrics")
        if settings.public_demo:
            if execution:
                execution = {**execution, "session_id": None, "sessions": []}
            if metrics_snapshot:
                metrics_snapshot = {**metrics_snapshot, "session_id": None}
        return {"timestamp": _now(), "session_id": None if settings.public_demo else session_id,
                "configuration": engine.configuration() if engine else snapshot.get("configuration", fallback_config),
                "execution": execution, "memory": engine.memory_snapshot() if engine else snapshot.get("memory"),
                "batching": batching.snapshot() if batching else None, "metrics": metrics_snapshot}

    @app.get("/api/benchmarks")
    async def benchmarks():
        return benchmark_payload(Path(__file__).resolve().parents[2], _now())

    @app.post("/api/inference/start", response_model=StatusResponse)
    async def start(request: InferenceStart):
        public_admin_guard()
        enforce_limits(request.prompt, 0, request.max_new_tokens)
        with state.lock:
            if (state.future is not None and not state.future.done()) or state.request_manager.has_requests:
                raise HTTPException(409, "an inference session is already running")
            if not request.prompt.strip():
                raise HTTPException(422, "prompt must contain non-whitespace text")
            descriptors, paths = model_catalog()
            if request.model_id not in paths:
                raise HTTPException(404, "local GPT-2 checkpoint is unavailable; see GET /api/models")
            descriptor = next(item for item in descriptors if item["id"] == request.model_id)
            base = EngineConfig.from_mapping({key: value for key, value in state.config.items()
                                              if key not in {"model", "telemetry_interval_seconds"}})
            try:
                runtime = base.updated({key: value for key, value in request.runtime.model_dump(exclude_unset=True).items()
                                        if value is not None}).to_dict() if request.runtime is not None else base.to_dict()
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            if runtime["device"] == "mps" and not mps_available():
                raise HTTPException(422, "MPS is unavailable; select CPU or auto")
            session_id = uuid.uuid4().hex; stop_event = Event()
            state.session_id, state.status, state.stop_event = session_id, "running", stop_event
            state.metrics = {}
            state.session = {"session_id": session_id, "status": "running", "model_id": request.model_id,
                             "prompt": request.prompt, "generated_text": "", "generated_tokens": 0,
                             "started_at": _now(), "elapsed_seconds": 0.0,
                             "updated_at": _now(),
                             "time_to_first_token": None, "tokens_per_second": None,
                             "peak_rss_bytes": psutil.Process().memory_info().rss, "kv_history": [], "summary": {},
                             "parameters": request.model_dump(exclude={"prompt", "runtime"}),
                             "runtime": dict(runtime)}
            state.execution_plan = None; state.schedule_snapshot = None; state.timeline_snapshot = []
            state.last_engine_snapshot = None
            emit("inference_started", session_id)
            def expire_legacy_request():
                stop_event.set()
                with state.lock:
                    if state.session_id == session_id and state.session is not None:
                        state.session["error"] = "request timed out"
                        state.session["status"] = "cancelling"
                        state.session["updated_at"] = _now()
            state.timeout_timer = Timer(settings.request_timeout_seconds, expire_legacy_request)
            state.timeout_timer.daemon = True
            state.timeout_timer.start()
            state.future = state.executor.submit(
                lambda: _run_legacy_serial(session_id, request, runtime, paths[request.model_id],
                                           descriptor["context_length"], stop_event))
            return StatusResponse(timestamp=_now(), session_id=session_id, status="running")

    @app.post("/api/inference/stop", response_model=StatusResponse)
    async def stop():
        public_admin_guard()
        with state.lock:
            legacy_running = state.future is not None and not state.future.done()
            if not legacy_running and state.request_manager.busy:
                listing = state.request_manager.list(limit=1)
                if listing["active_count"] > 1:
                    raise HTTPException(409, "multiple sessions are active; cancel a specific request by ID")
                active = listing.get("active")
                if active:
                    state.request_manager.cancel(active["request_id"])
                    return StatusResponse(timestamp=_now(), session_id=active["request_id"],
                                          status="cancelling", message="request cancellation requested")
            if state.status not in {"running", "cancelling"} or state.stop_event is None:
                return StatusResponse(timestamp=_now(), session_id=state.session_id, status=state.status, message="no running session")
            state.stop_event.set()
            if state.engine is not None:
                state.engine.stop()
            state.status = "cancelling"
            if state.session is not None:
                state.session["status"] = "cancelling"
                state.session["updated_at"] = _now()
            emit("inference_stop_requested", state.session_id)
            return StatusResponse(timestamp=_now(), session_id=state.session_id, status="cancelling")

    @app.websocket("/ws/metrics")
    async def websocket_metrics(websocket: WebSocket):
        if settings.public_demo:
            origin = websocket.headers.get("origin")
            if not origin or origin not in settings.cors_origins:
                await websocket.close(code=1008)
                return
        await websocket.accept()
        signal = asyncio.Event()
        subscriber = (asyncio.get_running_loop(), signal)
        with state.lock:
            state.subscribers.add(subscriber)
        try:
            while True:
                signal.clear()
                with state.lock:
                    events = [] if settings.public_demo else list(state.events)[-32:]
                await websocket.send_json({"telemetry": telemetry().model_dump(), "events": events,
                                           "session": None if settings.public_demo else session_snapshot()})
                try:
                    await asyncio.wait_for(signal.wait(), timeout=max(0.1, float(state.config["telemetry_interval_seconds"])))
                except asyncio.TimeoutError:
                    pass
        except (WebSocketDisconnect, asyncio.CancelledError, RuntimeError):
            return
        finally:
            with state.lock:
                state.subscribers.discard(subscriber)

    return app


app = None
try:
    app = create_app()
except ImportError:
    pass
