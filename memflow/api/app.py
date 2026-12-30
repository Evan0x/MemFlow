"""Local FastAPI API for MemFlow sessions and telemetry."""

import asyncio
import json
import os
import platform
import time
import uuid
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event, RLock
from typing import Optional

import psutil

from .schemas import (ConfigCapabilitiesResponse, ConfigFieldCapability, ConfigResponse, ConfigUpdate,
                      InferenceStart, ModelsResponse, StatusResponse, SystemResponse, TelemetryResponse, Metric)


class _State:
    def __init__(self):
        self.lock = RLock()
        self.config = {"model": "gpt2", "budget_bytes": 256 * 1024 * 1024, "policy": "adaptive",
                       "prefetch_depth": 0, "kv_cache": False, "kv_block_size": 16,
                       "kv_budget_bytes": None, "quantization": "fp32", "telemetry_interval_seconds": 1.0}
        self.session_id: Optional[str] = None
        self.status = "idle"
        self.future: Optional[Future] = None
        self.stop_event: Optional[Event] = None
        self.adapter = None
        self.metrics = {}
        self.execution_plan = None
        self.schedule_snapshot = None
        self.events = deque(maxlen=512)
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
    app = FastAPI(title="MemFlow API", version="0.1.0")
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost", "http://127.0.0.1"],
                       allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
                       allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

    def telemetry():
        with state.lock:
            adapter = state.adapter
            rss = psutil.Process().memory_info().rss
            manager = getattr(adapter, "memory_manager", None)
            kv = getattr(adapter, "kv_cache", None)
            hits = manager.cache_hits if manager else None
            misses = manager.cache_misses if manager else None
            registry = []
            if manager:
                registry = [{"tensor_name": tensor_id, "size_bytes": record.metadata.logical_size_bytes,
                             "dtype": record.storage_dtype or str(record.metadata.dtype),
                             "resident": record.resident, "access_count": record.access_count,
                             "pinned": record.pin_count > 0} for tensor_id, record in manager.records.items()]
            metrics = {
                "process_rss": _metric(rss, "bytes"),
                "managed_cache": _metric(manager.managed_bytes if manager else None, "bytes", bool(manager), "inference not active" if not manager else None),
                "managed_weight_memory": _metric(manager.managed_bytes if manager else None, "bytes", bool(manager), "inference not active" if not manager else None),
                "current_budget": _metric(manager.budget_bytes if manager else None, "bytes", bool(manager), "inference not active" if not manager else None),
                "in_flight_reservations": _metric(manager.reserved_bytes if manager else None, "bytes", bool(manager), "inference not active" if not manager else None),
                "cache_hits": _metric(hits, "count", bool(manager), "inference not active" if not manager else None),
                "cache_misses": _metric(misses, "count", bool(manager), "inference not active" if not manager else None),
                "cache_hit_rate": _metric(hits / (hits + misses) if hits is not None and misses is not None and hits + misses else None, "ratio", bool(manager) and bool(hits is not None and misses is not None and hits + misses), "not enough accesses" if manager else "inference not active"),
                "eviction_count": _metric(manager.eviction_count if manager else None, "count", bool(manager), "inference not active" if not manager else None),
                "prefetch_wait_seconds": _metric(getattr(getattr(adapter, "scheduler", None), "io_wait_seconds", None), "seconds", bool(adapter), "inference not active" if not adapter else None),
                "inference_latency": _metric(state.metrics.get("latency"), "seconds", "latency" in state.metrics, "not available" if "latency" not in state.metrics else None),
                "throughput": _metric(state.metrics.get("throughput"), "tokens/second", "throughput" in state.metrics, "not available" if "throughput" not in state.metrics else None),
                "kv_logical": _metric(kv.logical_bytes if kv else None, "bytes", bool(kv), "KV cache disabled" if not kv else None),
                "kv_resident": _metric(kv.resident_bytes if kv else None, "bytes", bool(kv), "KV cache disabled" if not kv else None),
                "kv_offloaded": _metric(kv.offloaded_bytes if kv else None, "bytes", bool(kv), "KV cache disabled" if not kv else None),
            }
            return TelemetryResponse(timestamp=_now(), session_id=state.session_id, metrics=metrics, registry=registry, events=list(state.events)[-64:])

    def run_inference(session_id, request, config, stop_event):
        adapter = None
        try:
            from transformers import AutoTokenizer
            from ..gpt2 import GPT2Adapter
            tokenizer = AutoTokenizer.from_pretrained(config["model"])
            adapter = GPT2Adapter.from_pretrained(config["model"], budget_bytes=config["budget_bytes"],
                policy=config["policy"], prefetch_depth=config["prefetch_depth"], use_kv_cache=config["kv_cache"],
                kv_block_size=config["kv_block_size"], kv_budget_bytes=config["kv_budget_bytes"],
                quantization_policy=config["quantization"])
            with state.lock:
                state.adapter = adapter
                state.events.append({"timestamp": _now(), "event": "inference_loaded", "session_id": session_id})
            inputs = tokenizer(request.prompt, return_tensors="pt")["input_ids"]
            started = time.perf_counter()
            output, metrics = adapter.generate(inputs, request.max_new_tokens, stop_event=stop_event)
            elapsed = time.perf_counter() - started
            generated = max(0, output.shape[1] - inputs.shape[1])
            with state.lock:
                state.metrics = {"latency": metrics.time_to_first_token, "throughput": metrics.tokens_per_second,
                                 "generated_tokens": generated, "kv_logical": metrics.kv_logical_bytes}
                state.execution_plan = adapter.execution_graph.to_dict() if hasattr(adapter, "execution_graph") else None
                state.schedule_snapshot = {"decisions": [getattr(item, "__dict__", item) for item in getattr(adapter.scheduler, "decisions", [])],
                                           "metrics": {"missed_deadlines": getattr(adapter.scheduler, "missed_deadlines", 0),
                                                       "io_wait_seconds": getattr(adapter.scheduler, "io_wait_seconds", 0.0)}}
                state.status = "cancelled" if stop_event.is_set() else "completed"
                state.events.append({"timestamp": _now(), "event": state.status, "session_id": session_id,
                                     "elapsed_seconds": elapsed, "generated_tokens": generated})
        except Exception as exc:
            with state.lock:
                state.status = "error"; state.events.append({"timestamp": _now(), "event": "error", "message": str(exc)})
        finally:
            if adapter is not None:
                adapter.close()
            with state.lock:
                state.adapter = None

    @app.get("/api/health", response_model=StatusResponse)
    async def health():
        return StatusResponse(timestamp=_now(), session_id=state.session_id, status=state.status)

    @app.get("/api/system", response_model=SystemResponse)
    async def system():
        return SystemResponse(timestamp=_now(), system={"platform": platform.platform(), "python": platform.python_version(), "cpu": platform.machine(), "logical_cpus": os.cpu_count(), "memory_bytes": psutil.virtual_memory().total})

    @app.get("/api/models", response_model=ModelsResponse)
    async def models():
        return ModelsResponse(timestamp=_now(), models=[{"id": "gpt2", "supported": True, "weights": "Hugging Face safetensors", "device": "cpu"}])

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
            "model": unavailable("Only GPT-2 small is available through this API.", "Model selection is fixed to GPT-2 small."),
            "policy": field("Resident weight eviction: FIFO favors age; LRU recency; LFU frequency; Adaptive uses observed cost, frequency, urgency and size.", choices=["fifo", "lru", "lfu", "adaptive"]),
            "budget_bytes": field("Managed weight-cache capacity in bytes. Activations, KV cache and runtime overhead are separate.", minimum=1),
            "prefetch_depth": field("Zero disables prefetch and predictive scheduling. The GPT-2 adapter uses this value for both prefetch depth and scheduler lookahead.", minimum=0, maximum=12),
            "kv_cache": field("Retains attention history for incremental generation. KV memory is additional to the weight-cache budget."),
            "kv_block_size": field("Tokens per disk-backed KV block. Smaller blocks reduce transfer granularity but increase metadata and I/O operations.", minimum=1, maximum=1024),
            "kv_budget_bytes": field("Optional RAM capacity for KV blocks. Null uses the weight-cache budget value as the KV limit; this is not a shared total-process budget.", minimum=1, nullable=True),
            "quantization": field("Weight storage representation. FP16 and INT8 reduce storage size but may add conversion cost; GPT-2 INT8 keeps embeddings and normalization in FP16.", choices=["fp32", "fp16", "int8"]),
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
            return {"timestamp": _now(), "session_id": state.session_id, "status": state.status,
                    "timeline": list(getattr(getattr(adapter, "scheduler", None), "timeline", [])),
                    "schedule": state.schedule_snapshot,
                    "plan": adapter.execution_graph.to_dict() if adapter is not None and hasattr(adapter, "execution_graph") else state.execution_plan,
                    "events": list(state.events)}

    @app.get("/api/benchmarks")
    async def benchmarks():
        root = Path(__file__).resolve().parents[2]
        source = next((path for path in (root / "benchmark-results-after", root / "benchmark-results")
                       if path.is_dir()), None)
        if source is None:
            return {"timestamp": _now(), "available": False, "reason": "No local benchmark results found", "results": []}
        results, environment = [], None
        for path in sorted(source.glob("budget-*/results.json")):
            try:
                data = json.loads(path.read_text())
                if not isinstance(data.get("results"), list):
                    continue
                if environment is not None and data.get("environment") != environment:
                    continue
                environment = environment or data.get("environment")
                results.extend(row for row in data["results"] if isinstance(row, dict))
            except (OSError, ValueError, TypeError):
                continue
        return {"timestamp": _now(), "available": bool(results),
                "reason": None if results else "No readable local benchmark results found",
                "source": source.name, "environment": environment, "results": results}

    @app.post("/api/inference/start", response_model=StatusResponse)
    async def start(request: InferenceStart):
        with state.lock:
            if state.future is not None and not state.future.done():
                raise HTTPException(409, "an inference session is already running")
            session_id = uuid.uuid4().hex; stop_event = Event()
            state.session_id, state.status, state.stop_event = session_id, "running", stop_event
            state.metrics = {}; state.events.append({"timestamp": _now(), "event": "inference_started", "session_id": session_id})
            state.future = state.executor.submit(run_inference, session_id, request, dict(state.config), stop_event)
            return StatusResponse(timestamp=_now(), session_id=session_id, status="running")

    @app.post("/api/inference/stop", response_model=StatusResponse)
    async def stop():
        with state.lock:
            if state.status != "running" or state.stop_event is None:
                return StatusResponse(timestamp=_now(), session_id=state.session_id, status=state.status, message="no running session")
            state.stop_event.set()
            state.events.append({"timestamp": _now(), "event": "inference_stop_requested", "session_id": state.session_id})
            return StatusResponse(timestamp=_now(), session_id=state.session_id, status="cancelling")

    @app.websocket("/ws/metrics")
    async def websocket_metrics(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                with state.lock:
                    events = list(state.events)[-32:]
                await websocket.send_json({"telemetry": telemetry().model_dump(), "events": events})
                await asyncio.sleep(max(0.1, float(state.config["telemetry_interval_seconds"])))
        except (WebSocketDisconnect, asyncio.CancelledError):
            return

    return app


app = None
try:
    app = create_app()
except ImportError:
    pass
