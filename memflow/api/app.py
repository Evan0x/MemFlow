"""Local FastAPI API for MemFlow sessions and telemetry."""

import asyncio
import os
import platform
import tempfile
import time
import uuid
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event, RLock
from typing import Optional

import psutil
from ..device import DeviceBackend, mps_available

from .models import available_models
from .benchmarks import benchmark_payload
from .schemas import (ConfigCapabilitiesResponse, ConfigFieldCapability, ConfigResponse, ConfigUpdate,
                      InferenceStart, ModelsResponse, SessionResponse, StatusResponse, SystemResponse,
                      TelemetryResponse, Metric)


class _State:
    def __init__(self):
        self.lock = RLock()
        self.config = {"model": "gpt2", "budget_bytes": 256 * 1024 * 1024, "policy": "adaptive",
                       "prefetch_depth": 0, "kv_cache": False, "kv_block_size": 16,
                       "kv_budget_bytes": None, "quantization": "fp32", "device": "cpu",
                       "telemetry_interval_seconds": 1.0}
        self.session_id: Optional[str] = None
        self.status = "idle"
        self.future: Optional[Future] = None
        self.stop_event: Optional[Event] = None
        self.adapter = None
        self.metrics = {}
        self.session = None
        self.next_event_id = 0
        self.execution_plan = None
        self.schedule_snapshot = None
        self.timeline_snapshot = []
        self.events = deque(maxlen=512)
        self.subscribers = set()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="memflow-api")


def _now():
    return time.time()


def _metric(value, unit, available=True, reason=None):
    return Metric(value=value, unit=unit, available=available, reason=reason)


def create_app():
    try:
        from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
        from fastapi.middleware.cors import CORSMiddleware
    except ImportError as exc:
        raise ImportError("API dependencies unavailable; install with: python -m pip install -e '.[api]'") from exc
    state = _State()

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            with state.lock:
                if state.stop_event is not None:
                    state.stop_event.set()
            await asyncio.to_thread(state.executor.shutdown, wait=True, cancel_futures=True)

    app = FastAPI(title="MemFlow API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost", "http://127.0.0.1"],
                       allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
                       allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

    def emit(event, session_id=None, **details):
        with state.lock:
            state.next_event_id += 1
            state.events.append({"id": state.next_event_id, "timestamp": _now(), "event": event,
                                 "session_id": session_id or state.session_id, **details})
            if event in {"token_generated", "model_loading", "inference_loaded", "completed",
                         "cancelled", "error", "inference_started", "inference_stop_requested"}:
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

    def telemetry():
        with state.lock:
            adapter = state.adapter
            rss = psutil.Process().memory_info().rss
            manager = getattr(adapter, "memory_manager", None)
            kv = getattr(adapter, "kv_cache", None)
            mps = DeviceBackend("mps").memory() if mps_available() else None
            hits = manager.cache_hits if manager else None
            misses = manager.cache_misses if manager else None
            registry = []
            if manager:
                registry = [{"tensor_name": tensor_id, "size_bytes": record.metadata.logical_size_bytes,
                             "dtype": record.storage_dtype or str(record.metadata.dtype),
                             "resident": record.resident, "device": record.resident_device,
                             "access_count": record.access_count,
                             "pinned": record.pin_count > 0} for tensor_id, record in manager.records.items()]
            metrics = {
                "process_rss": _metric(rss, "bytes"),
                "managed_cache": _metric(manager.managed_bytes if manager else None, "bytes", bool(manager), "inference not active" if not manager else None),
                "managed_weight_memory": _metric(manager.managed_bytes if manager else None, "bytes", bool(manager), "inference not active" if not manager else None),
                "managed_cpu_bytes": _metric(manager.managed_cpu_bytes if manager else None, "bytes", bool(manager), "inference not active" if not manager else None),
                "managed_mps_bytes": _metric(manager.managed_mps_bytes if manager else None, "bytes", bool(manager), "inference not active" if not manager else None),
                "mps_available": _metric(int(mps_available()), "boolean"),
                "mps_active": _metric(int(bool(adapter and adapter.backend.name == "mps")), "boolean"),
                "mps_allocated_bytes": _metric(mps.allocated_bytes if mps else None, "bytes", bool(mps and mps.allocated_bytes is not None), "MPS unavailable or metric unsupported" if mps is None or mps.allocated_bytes is None else None),
                "mps_driver_allocated_bytes": _metric(mps.driver_allocated_bytes if mps else None, "bytes", bool(mps and mps.driver_allocated_bytes is not None), "MPS unavailable or metric unsupported" if mps is None or mps.driver_allocated_bytes is None else None),
                "mps_recommended_max_bytes": _metric(mps.recommended_max_bytes if mps else None, "bytes", bool(mps and mps.recommended_max_bytes is not None), "MPS unavailable or metric unsupported" if mps is None or mps.recommended_max_bytes is None else None),
                "current_budget": _metric(manager.budget_bytes if manager else None, "bytes", bool(manager), "inference not active" if not manager else None),
                "in_flight_reservations": _metric(manager.reserved_bytes if manager else None, "bytes", bool(manager), "inference not active" if not manager else None),
                "cache_hits": _metric(hits, "count", bool(manager), "inference not active" if not manager else None),
                "cache_misses": _metric(misses, "count", bool(manager), "inference not active" if not manager else None),
                "cache_hit_rate": _metric(hits / (hits + misses) if hits is not None and misses is not None and hits + misses else None, "ratio", bool(manager) and bool(hits is not None and misses is not None and hits + misses), "not enough accesses" if manager else "inference not active"),
                "eviction_count": _metric(manager.eviction_count if manager else None, "count", bool(manager), "inference not active" if not manager else None),
                "prefetch_wait_seconds": _metric(getattr(getattr(adapter, "scheduler", None), "io_wait_seconds", None), "seconds", bool(adapter), "inference not active" if not adapter else None),
                "inference_latency": _metric(state.metrics.get("latency"), "seconds", "latency" in state.metrics, "not available" if "latency" not in state.metrics else None),
                "time_to_first_token": _metric(state.metrics.get("ttft"), "seconds", "ttft" in state.metrics, "first token not generated" if "ttft" not in state.metrics else None),
                "throughput": _metric(state.metrics.get("throughput"), "tokens/second", "throughput" in state.metrics, "not available" if "throughput" not in state.metrics else None),
                "kv_logical": _metric(kv.logical_bytes if kv else None, "bytes", bool(kv), "KV cache disabled" if not kv else None),
                "kv_resident": _metric(kv.resident_bytes if kv else None, "bytes", bool(kv), "KV cache disabled" if not kv else None),
                "kv_offloaded": _metric(kv.offloaded_bytes if kv else None, "bytes", bool(kv), "KV cache disabled" if not kv else None),
            }
            return TelemetryResponse(timestamp=_now(), session_id=state.session_id, metrics=metrics, registry=registry, events=list(state.events)[-64:])

    def run_inference(session_id, request, config, model_path, context_length, stop_event):
        adapter = None
        storage_dir = None
        request_started = time.perf_counter()
        try:
            from transformers import AutoTokenizer
            from ..gpt2 import GPT2Adapter
            from ..storage import TensorStorage
            emit("model_loading", session_id)
            tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
            inputs = tokenizer(request.prompt, return_tensors="pt")["input_ids"]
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
            storage_dir = tempfile.TemporaryDirectory(prefix="memflow-api-")
            adapter = GPT2Adapter.from_pretrained(str(model_path), storage=TensorStorage(storage_dir.name),
                budget_bytes=config["budget_bytes"],
                policy=config["policy"], prefetch_depth=config["prefetch_depth"], use_kv_cache=config["kv_cache"],
                kv_block_size=config["kv_block_size"], kv_budget_bytes=config["kv_budget_bytes"],
                quantization_policy=config["quantization"], device=config["device"])
            with state.lock:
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

            output, _ = adapter.generate(inputs, request.max_new_tokens, stop_event=stop_event,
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
            try:
                if adapter is not None:
                    adapter.close()
                    if adapter.kv_cache is not None:
                        adapter.kv_cache.clear()
            finally:
                with state.lock:
                    state.adapter = None
                if storage_dir is not None:
                    storage_dir.cleanup()

    @app.get("/api/health", response_model=StatusResponse)
    async def health():
        return StatusResponse(timestamp=_now(), session_id=state.session_id, status=state.status)

    @app.get("/api/system", response_model=SystemResponse)
    async def system():
        return SystemResponse(timestamp=_now(), system={"platform": platform.platform(), "python": platform.python_version(), "cpu": platform.machine(), "logical_cpus": os.cpu_count(), "memory_bytes": psutil.virtual_memory().total,
                                                       "device_backends": {"cpu": True, "mps": mps_available()}})

    @app.get("/api/models", response_model=ModelsResponse)
    async def models():
        descriptors, _ = available_models()
        return ModelsResponse(timestamp=_now(), models=descriptors)

    @app.get("/api/inference/session", response_model=SessionResponse)
    async def inference_session():
        return SessionResponse(timestamp=_now(), session=session_snapshot())

    @app.get("/api/config", response_model=ConfigResponse)
    async def get_config():
        with state.lock:
            return ConfigResponse(timestamp=_now(), config=dict(state.config))

    @app.get("/api/config/capabilities", response_model=ConfigCapabilitiesResponse)
    async def config_capabilities():
        def field(description, **kwargs):
            return ConfigFieldCapability(editable=True, description=description, **kwargs)
        unavailable = lambda description, reason: ConfigFieldCapability(
            editable=False, description=description, reason=reason)
        return ConfigCapabilitiesResponse(timestamp=_now(), fields={
            "model": unavailable("Saved default model is GPT-2 small.", "Choose another discovered local GPT-2 checkpoint per inference session in the Playground."),
            "policy": field("Resident weight eviction: FIFO favors age; LRU recency; LFU frequency; Adaptive uses observed cost, frequency, urgency and size.", choices=["fifo", "lru", "lfu", "adaptive"]),
            "budget_bytes": field("Managed weight-cache capacity in bytes. Activations, KV cache and runtime overhead are separate.", minimum=1),
            "prefetch_depth": field("Zero disables prefetch and predictive scheduling. The GPT-2 adapter uses this value for both prefetch depth and scheduler lookahead.", minimum=0, maximum=12),
            "kv_cache": field("Retains attention history for incremental generation. KV memory is additional to the weight-cache budget."),
            "kv_block_size": field("Tokens per disk-backed KV block. Smaller blocks reduce transfer granularity but increase metadata and I/O operations.", minimum=1, maximum=1024),
            "kv_budget_bytes": field("Optional RAM capacity for KV blocks. Null uses the weight-cache budget value as the KV limit; this is not a shared total-process budget.", minimum=1, nullable=True),
            "quantization": field("Weight storage representation. FP16 and INT8 reduce storage size but may add conversion cost; GPT-2 INT8 keeps embeddings and normalization in FP16.", choices=["fp32", "fp16", "int8"]),
            "device": field("Compute on CPU or Apple MPS. Auto selects MPS when available, otherwise CPU. Weight cache and process RSS share unified memory on Apple Silicon.", choices=["cpu", "auto"] + (["mps"] if mps_available() else [])),
            "telemetry_interval_seconds": field("WebSocket sampling interval in seconds.", minimum=0.1, maximum=60, requires_restart=False),
            "scheduling_lookahead": unavailable("Independent scheduler lookahead.", "The GPT-2 adapter currently binds lookahead to prefetch depth."),
            "dynamic_budget": unavailable("Automatic weight-cache budget adjustment.", "DynamicBudgetController is not wired into API inference sessions."),
            "adaptive_coefficients": unavailable("Adaptive alpha, beta, gamma, delta and epsilon.", "The GPT-2 API constructs AdaptivePolicy with default coefficients; custom values are not passed through."),
            "kv_policy": unavailable("KV-cache eviction policy.", "The GPT-2 adapter currently uses fixed LRU for KV blocks."),
        })

    @app.post("/api/config", response_model=ConfigResponse)
    async def set_config(request: ConfigUpdate):
        with state.lock:
            if state.future is not None and not state.future.done():
                raise HTTPException(409, "cannot change configuration during inference")
            updates = request.model_dump(exclude_unset=True)
            if any(value is None for key, value in updates.items() if key != "kv_budget_bytes"):
                raise HTTPException(422, "null is only supported for kv_budget_bytes")
            if updates.get("device") == "mps" and not mps_available():
                raise HTTPException(422, "MPS is unavailable; select CPU or auto")
            state.config.update(updates)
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
            return {"timestamp": _now(), "session_id": state.session_id, "status": state.status,
                    "timeline": list(scheduler.timeline[-256:]) if scheduler is not None else state.timeline_snapshot,
                    "schedule": schedule,
                    "plan": adapter.execution_graph.to_dict() if adapter is not None and hasattr(adapter, "execution_graph") else state.execution_plan,
                    "events": list(state.events)[-256:]}

    @app.get("/api/benchmarks")
    async def benchmarks():
        return benchmark_payload(Path(__file__).resolve().parents[2], _now())

    @app.post("/api/inference/start", response_model=StatusResponse)
    async def start(request: InferenceStart):
        with state.lock:
            if state.future is not None and not state.future.done():
                raise HTTPException(409, "an inference session is already running")
            if not request.prompt.strip():
                raise HTTPException(422, "prompt must contain non-whitespace text")
            descriptors, paths = available_models()
            if request.model_id not in paths:
                raise HTTPException(404, "local GPT-2 checkpoint is unavailable; see GET /api/models")
            descriptor = next(item for item in descriptors if item["id"] == request.model_id)
            runtime = dict(state.config)
            if request.runtime is not None:
                runtime.update({key: value for key, value in request.runtime.model_dump().items()
                                if key != "device" or value is not None})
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
                             "runtime": {key: runtime[key] for key in ("budget_bytes", "policy", "prefetch_depth", "kv_cache", "kv_block_size", "kv_budget_bytes", "quantization", "device")}}
            state.execution_plan = None; state.schedule_snapshot = None; state.timeline_snapshot = []
            emit("inference_started", session_id)
            state.future = state.executor.submit(run_inference, session_id, request, runtime,
                                                  paths[request.model_id], descriptor["context_length"], stop_event)
            return StatusResponse(timestamp=_now(), session_id=session_id, status="running")

    @app.post("/api/inference/stop", response_model=StatusResponse)
    async def stop():
        with state.lock:
            if state.status not in {"running", "cancelling"} or state.stop_event is None:
                return StatusResponse(timestamp=_now(), session_id=state.session_id, status=state.status, message="no running session")
            state.stop_event.set()
            state.status = "cancelling"
            if state.session is not None:
                state.session["status"] = "cancelling"
                state.session["updated_at"] = _now()
            emit("inference_stop_requested", state.session_id)
            return StatusResponse(timestamp=_now(), session_id=state.session_id, status="cancelling")

    @app.websocket("/ws/metrics")
    async def websocket_metrics(websocket: WebSocket):
        await websocket.accept()
        signal = asyncio.Event()
        subscriber = (asyncio.get_running_loop(), signal)
        with state.lock:
            state.subscribers.add(subscriber)
        try:
            while True:
                signal.clear()
                with state.lock:
                    events = list(state.events)[-32:]
                await websocket.send_json({"telemetry": telemetry().model_dump(), "events": events,
                                           "session": session_snapshot()})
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
