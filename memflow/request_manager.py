"""Bounded FIFO admission and lifecycle tracking for inference requests."""

from __future__ import annotations

import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from enum import Enum
from threading import Condition, Event, RLock, Thread
from typing import Callable, Optional

from .request_scheduling import RequestSchedulingContext, make_request_policy


class RequestState(str, Enum):
    QUEUED = "Queued"
    ADMITTED = "Admitted"
    PREFILLING = "Prefilling"
    DECODING = "Decoding"
    COMPLETED = "Completed"
    CANCELLED = "Cancelled"
    FAILED = "Failed"


_TERMINAL = {RequestState.COMPLETED, RequestState.CANCELLED, RequestState.FAILED}


@dataclass
class InferenceRequest:
    """One submitted generation, with wall-clock timestamps and live metrics."""

    model_id: str
    input_tokens: list[int]
    generation_parameters: dict
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: float = field(default_factory=time.time)
    state: RequestState = RequestState.QUEUED
    timestamps: dict = field(default_factory=dict)
    estimated_memory_bytes: Optional[int] = None
    priority: int = 0
    prompt: str = ""
    generated_text: str = ""
    generated_tokens: int = 0
    finish_reason: Optional[str] = None
    error: Optional[str] = None
    session_metrics: Optional[dict] = None
    cancel_event: Event = field(default_factory=Event, repr=False, compare=False)
    last_scheduled_at: Optional[float] = field(default=None, repr=False, compare=False)
    service_count: int = field(default=0, repr=False, compare=False)

    def __post_init__(self):
        if not 0 <= self.priority <= 10:
            raise ValueError("request priority must be in [0, 10]")
        self.timestamps.setdefault("queued_at", self.created_at)

    def metrics(self) -> dict:
        started = self.timestamps.get("started_at")
        now = time.time()
        completed = self.timestamps.get("completed_at")
        waiting_end = started or completed or now
        queued_at = self.timestamps.get("queued_at", self.created_at)
        return {
            "waiting_seconds": max(0.0, waiting_end - queued_at),
            "execution_seconds": max(0.0, (completed or now) - started) if started else None,
            "time_to_first_token_seconds": (self.timestamps["first_token_at"] - started)
            if started is not None and "first_token_at" in self.timestamps else None,
            "end_to_end_seconds": max(0.0, (completed or now) - self.created_at),
            "estimated_memory_bytes": self.estimated_memory_bytes,
            "priority": self.priority,
            "generated_tokens": self.generated_tokens,
            "finish_reason": self.finish_reason,
        }

    def snapshot(self) -> dict:
        return {
            "request_id": self.request_id,
            "model_id": self.model_id,
            "input_token_count": len(self.input_tokens),
            "generation_parameters": dict(self.generation_parameters),
            "created_at": self.created_at,
            "timestamps": dict(self.timestamps),
            "state": self.state.value,
            "metrics": self.metrics(),
            "estimated_memory_bytes": self.estimated_memory_bytes,
            "priority": self.priority,
            "generated_text": self.generated_text,
            "generated_tokens": self.generated_tokens,
            "finish_reason": self.finish_reason,
            "error": self.error,
            "session_metrics": dict(self.session_metrics) if self.session_metrics else None,
        }


class RequestQueue:
    """A bounded, thread-safe FIFO queue with removable pending requests."""

    def __init__(self, maxsize: int):
        if maxsize < 1:
            raise ValueError("request queue capacity must be at least 1")
        self.maxsize = int(maxsize)
        self._items = deque()
        self._condition = Condition(RLock())
        self._closed = False

    def put_nowait(self, item: InferenceRequest):
        with self._condition:
            if self._closed:
                raise RuntimeError("request queue is closed")
            if len(self._items) >= self.maxsize:
                raise OverflowError("inference request queue is full")
            self._items.append(item)
            self._condition.notify()

    def get(self) -> Optional[InferenceRequest]:
        with self._condition:
            while not self._items and not self._closed:
                self._condition.wait()
            return self._items.popleft() if self._items else None

    def wait_for_items(self) -> bool:
        with self._condition:
            while not self._items and not self._closed:
                self._condition.wait()
            return bool(self._items)

    def get_nowait(self) -> Optional[InferenceRequest]:
        with self._condition:
            return self._items.popleft() if self._items else None

    def remove(self, request_id: str) -> Optional[InferenceRequest]:
        with self._condition:
            for index, item in enumerate(self._items):
                if item.request_id == request_id:
                    del self._items[index]
                    return item
            return None

    def snapshot(self) -> list[InferenceRequest]:
        with self._condition:
            return list(self._items)

    def qsize(self) -> int:
        with self._condition:
            return len(self._items)

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()


class RequestManager:
    """Bounded admission with pluggable request-level iteration ordering."""

    def __init__(self, executor: Callable, *, max_queue_capacity: int = 16,
                 max_records: int = 512, on_event: Optional[Callable] = None,
                 session_factory: Optional[Callable] = None, max_concurrent_sessions: int = 1,
                 batch_mode: str = "continuous", scheduling_policy="fifo",
                 scheduling_coefficients=None, max_wait_seconds: float = 30.0,
                 aging_seconds: float = 10.0, context_provider: Optional[Callable] = None,
                 batch_engine_provider: Optional[Callable] = None):
        if max_concurrent_sessions < 1:
            raise ValueError("maximum concurrent sessions must be positive")
        if batch_mode not in {"continuous", "static", "sequential"}:
            raise ValueError("unknown batch mode")
        self.queue = RequestQueue(max_queue_capacity)
        self.executor = executor
        self.max_records = max(1, int(max_records))
        self.on_event = on_event
        self.session_factory = session_factory
        self.max_concurrent_sessions = max_concurrent_sessions
        self.batch_mode = batch_mode
        self.batch_engine = None
        self.scheduling_policy = make_request_policy(scheduling_policy, scheduling_coefficients)
        if max_wait_seconds <= 0 or aging_seconds <= 0:
            raise ValueError("request aging intervals must be positive")
        self.max_wait_seconds = float(max_wait_seconds)
        self.aging_seconds = float(aging_seconds)
        self.context_provider = context_provider
        self.batch_engine_provider = batch_engine_provider
        self.decisions = deque(maxlen=512)
        self.scheduling_overhead_seconds = 0.0
        self.preemptions = 0
        self.preemption_selection_seconds = 0.0
        self._last_selected_ids = frozenset()
        self._wait_samples = deque(maxlen=512)
        self._created_at = time.time()
        self._lock = RLock()
        self._records: OrderedDict[str, InferenceRequest] = OrderedDict()
        self._active: Optional[InferenceRequest] = None
        self._active_sessions = OrderedDict()
        self._closed = False
        self._thread = Thread(target=self._work_cooperative if session_factory else self._work,
                              name="memflow-request-queue", daemon=True)
        self._thread.start()

    def _notify(self, request: InferenceRequest, event: str, **details):
        if self.on_event is not None:
            try:
                self.on_event(event, request.snapshot(), details)
            except Exception:
                pass

    def _transition(self, request: InferenceRequest, state: RequestState, **details):
        with self._lock:
            if request.state in _TERMINAL:
                return False
            request.state = state
            stamp_key = {
                RequestState.QUEUED: "queued_at", RequestState.ADMITTED: "admitted_at",
                RequestState.PREFILLING: "started_at", RequestState.DECODING: "decoding_at",
            }.get(state)
            if stamp_key:
                request.timestamps.setdefault(stamp_key, time.time())
            if state == RequestState.ADMITTED:
                self._wait_samples.append(max(0.0, request.timestamps["admitted_at"] - request.timestamps["queued_at"]))
            if state in _TERMINAL:
                request.timestamps["completed_at"] = time.time()
                if state == RequestState.CANCELLED:
                    request.timestamps["cancelled_at"] = request.timestamps["completed_at"]
                elif state == RequestState.FAILED:
                    request.timestamps["failed_at"] = request.timestamps["completed_at"]
            snapshot = request.snapshot()
        self._notify(request, "state_changed", state=state.value, **details)
        return snapshot

    def submit(self, request: InferenceRequest, admission_check: Optional[Callable] = None) -> dict:
        with self._lock:
            if self._closed:
                raise RuntimeError("request manager is shutting down")
            if admission_check is not None:
                estimate, error = admission_check(request)
                request.estimated_memory_bytes = estimate
                if error:
                    raise ValueError(error)
            request.timestamps["queued_at"] = time.time()
            try:
                self.queue.put_nowait(request)
            except OverflowError:
                raise
            self._records[request.request_id] = request
            self._prune_locked()
            snapshot = request.snapshot()
            position = self.queue.qsize()
        self._notify(request, "submitted", queue_position=position)
        return snapshot

    def _prune_locked(self):
        if len(self._records) <= self.max_records:
            return
        for request_id, request in list(self._records.items()):
            if len(self._records) <= self.max_records:
                break
            if request.state in _TERMINAL:
                self._records.pop(request_id, None)

    def configure_scheduling(self, *, policy=None, coefficients=None,
                             max_wait_seconds=None, aging_seconds=None):
        with self._lock:
            if self.has_requests:
                raise RuntimeError("change request scheduling only while idle")
            next_policy = make_request_policy(policy or self.scheduling_policy.name,
                                              coefficients if coefficients is not None else self.scheduling_policy.coefficients)
            next_wait = self.max_wait_seconds if max_wait_seconds is None else float(max_wait_seconds)
            next_aging = self.aging_seconds if aging_seconds is None else float(aging_seconds)
            if next_wait <= 0 or next_aging <= 0:
                raise ValueError("request aging intervals must be positive")
            self.scheduling_policy, self.max_wait_seconds, self.aging_seconds = next_policy, next_wait, next_aging

    def _context(self, requests):
        if self.context_provider is not None:
            budget, prefix_lookup = self.context_provider(requests)
        else:
            budget = max((item.generation_parameters.get("runtime", {}).get("budget_bytes", 1)
                          for item in requests), default=1)
            prefix_lookup = None
        return RequestSchedulingContext(max(1, int(budget)), prefix_lookup,
                                        self.max_wait_seconds, self.aging_seconds,
                                        max((len(item.input_tokens) + int(item.generation_parameters.get("max_new_tokens", 1))
                                             - item.generated_tokens for item in requests), default=1))

    def _choose(self, candidates, stage):
        started = time.perf_counter()
        selected, detail = self.scheduling_policy.rank(candidates, self._context(candidates))
        elapsed = time.perf_counter() - started
        with self._lock:
            self.scheduling_overhead_seconds += elapsed
            self.decisions.append({"timestamp": time.time(), "stage": stage,
                                   "policy": self.scheduling_policy.name,
                                   "request_id": selected.request_id, "candidates": len(candidates),
                                   **detail})
        self._notify(selected, "scheduled", stage=stage, policy=self.scheduling_policy.name,
                     score=detail["score"], reason=detail["reason"])
        return selected

    @staticmethod
    def _expired(request):
        timeout = request.generation_parameters.get("request_timeout_seconds")
        return timeout is not None and time.time() - request.created_at >= float(timeout)

    def _expire_queued(self, pending):
        for request in pending:
            if self._expired(request):
                removed = self.queue.remove(request.request_id)
                if removed is not None:
                    request.error = "request timed out while queued"
                    request.timestamps["completed_at"] = time.time()
                    self._transition(request, RequestState.CANCELLED, message=request.error)

    def _next_queued(self):
        while self.queue.wait_for_items():
            pending = self.queue.snapshot()
            self._expire_queued(pending)
            pending = self.queue.snapshot()
            if pending:
                selected = self._choose(pending, "queue")
                item = self.queue.remove(selected.request_id)
                if item is not None:
                    return item
        return None

    def order_candidates(self, items):
        remaining, ordered = list(items), []
        while remaining:
            selected = self._choose([request for request, _ in remaining], "iteration")
            index = next(i for i, (request, _) in enumerate(remaining) if request is selected)
            ordered.append(remaining.pop(index))
        return ordered

    def record_iteration(self, selected, selection_seconds=0.0):
        now = time.time()
        selected_ids = frozenset(request.request_id for request, _ in selected)
        with self._lock:
            yielded = (self._last_selected_ids & self._active_sessions.keys()) - selected_ids
            if yielded:
                self.preemptions += 1
                self.preemption_selection_seconds += selection_seconds
            self._last_selected_ids = selected_ids
            for request, _ in selected:
                request.last_scheduled_at = now
                request.service_count += 1

    def scheduling_snapshot(self):
        with self._lock:
            waits = sorted(self._wait_samples)
            services = [request.service_count for request in self._active_sessions.values()]
            fairness = (sum(services) ** 2 / (len(services) * sum(count * count for count in services))
                        if services and any(services) else None)
            batch = self.batch_engine.snapshot() if self.batch_engine is not None else None
            return {"policy": self.scheduling_policy.name,
                    "coefficients": dict(self.scheduling_policy.coefficients),
                    "max_wait_seconds": self.max_wait_seconds, "aging_seconds": self.aging_seconds,
                    "decisions": list(self.decisions)[-64:],
                    "scheduling_overhead_seconds": self.scheduling_overhead_seconds,
                    "preemptions": self.preemptions,
                    "preemption_selection_seconds": self.preemption_selection_seconds,
                    "queue_wait_mean_seconds": sum(waits) / len(waits) if waits else None,
                    "queue_wait_p95_seconds": waits[min(len(waits)-1, int(0.95 * len(waits)))] if waits else None,
                    "active_service_fairness_jain": fairness,
                    "aggregate_tokens_per_second": batch.get("aggregate_tokens_per_second") if batch else None}

    def _work(self):
        while True:
            request = self._next_queued()
            if request is None:
                return
            with self._lock:
                already_cancelled = request.cancel_event.is_set()
            if already_cancelled:
                self._transition(request, RequestState.CANCELLED)
                continue
            with self._lock:
                self._active = request
            self._transition(request, RequestState.ADMITTED)
            self._transition(request, RequestState.PREFILLING)
            try:
                self.executor(request, self)
                self._transition(request, RequestState.CANCELLED if request.cancel_event.is_set()
                                 else RequestState.COMPLETED)
            except Exception as exc:
                with self._lock:
                    request.error = str(exc)
                self._transition(request, RequestState.CANCELLED if request.cancel_event.is_set()
                                 else RequestState.FAILED, message=str(exc))
            finally:
                with self._lock:
                    if self._active is request:
                        self._active = None
                    self._prune_locked()

    def first_token(self, request_id: str, at: Optional[float] = None):
        with self._lock:
            request = self._records.get(request_id)
            if request is None or request.state in _TERMINAL:
                return
            request.timestamps.setdefault("first_token_at", at if at is not None else time.time())
            request.state = RequestState.DECODING
        self._notify(request, "state_changed", state=RequestState.DECODING.value,
                     first_token_at=request.timestamps["first_token_at"])

    def update_session(self, request_id: str, metrics: dict):
        with self._lock:
            request = self._records.get(request_id)
            if request is not None:
                request.session_metrics = dict(metrics)
        if request is not None:
            self._notify(request, "session_updated")

    def update_output(self, request_id: str, *, text: str, generated_tokens: int):
        with self._lock:
            request = self._records.get(request_id)
            if request is None:
                return
            request.generated_text = text
            request.generated_tokens = generated_tokens
        self._notify(request, "output_updated", generated_tokens=generated_tokens)

    def cancel(self, request_id: str) -> Optional[dict]:
        with self._lock:
            request = self._records.get(request_id)
            if request is None:
                return None
            if request.state in _TERMINAL:
                return request.snapshot()
            request.cancel_event.set()
            removed = self.queue.remove(request_id)
            if removed is not None:
                request.state = RequestState.CANCELLED
                request.timestamps["completed_at"] = time.time()
                request.timestamps["cancelled_at"] = request.timestamps["completed_at"]
                snapshot = request.snapshot()
            else:
                snapshot = request.snapshot()
        self._notify(request, "cancel_requested", queued=removed is not None)
        if removed is not None:
            self._notify(request, "state_changed", state=RequestState.CANCELLED.value)
        return snapshot

    def get(self, request_id: str, *, include_prompt: bool = False) -> Optional[dict]:
        with self._lock:
            request = self._records.get(request_id)
            if request is None:
                return None
            snapshot = request.snapshot()
            if include_prompt:
                snapshot["prompt"] = request.prompt
            return snapshot

    def list(self, limit: int = 100) -> dict:
        with self._lock:
            retained = list(self._records.values())
            completed_count = sum(item.state == RequestState.COMPLETED for item in retained)
            records = retained[-max(1, min(int(limit), 512)):]
            def summary(request):
                item = request.snapshot()
                item.pop("generated_text", None)
                return item
            active_sessions = [summary(request) for request in self._active_sessions.values()]
            active = active_sessions[0] if active_sessions else summary(self._active) if self._active else None
            queued = [summary(request) for request in self.queue.snapshot()]
            items = [summary(request) for request in records]
            return {"timestamp": time.time(), "capacity": self.queue.maxsize,
                    "queued_count": len(queued), "active_count": len(active_sessions) if self.session_factory else int(active is not None),
                    "completed_count": completed_count,
                    "max_concurrent_sessions": self.max_concurrent_sessions,
                    "batching": self.batch_engine.snapshot() if self.batch_engine is not None else None,
                    "scheduling": self.scheduling_snapshot(),
                    "active": active, "active_sessions": active_sessions,
                    "queued": queued, "requests": items}

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._active is not None or bool(self._active_sessions)

    @property
    def has_requests(self) -> bool:
        with self._lock:
            return self.busy or self.queue.qsize() > 0

    def _work_cooperative(self):
        """One worker schedules whole prefill/decode steps or padded batches."""
        ready = deque()
        cohort_started = False
        while True:
            self._expire_queued(self.queue.snapshot())
            for active_request, _ in ready:
                if self._expired(active_request):
                    active_request.error = "request timed out during inference"
                    active_request.cancel_event.set()
            if not ready:
                cohort_started = False
                request = self._next_queued()
                if request is None:
                    return
                with self._lock:
                    self._active_sessions[request.request_id] = request
                try:
                    self._transition(request, RequestState.ADMITTED)
                    if request.cancel_event.is_set():
                        self._transition(request, RequestState.CANCELLED)
                        with self._lock:
                            self._active_sessions.pop(request.request_id, None)
                        continue
                    session = self.session_factory(request, self)
                    ready.append((request, session))
                except Exception as exc:
                    with self._lock:
                        request.error = str(exc)
                        self._active_sessions.pop(request.request_id, None)
                    self._transition(request, RequestState.CANCELLED if request.cancel_event.is_set() else RequestState.FAILED,
                                     message=str(exc))
                    continue
            while (len(ready) < self.max_concurrent_sessions and
                   not (self.batch_mode == "static" and cohort_started)):
                pending = self.queue.snapshot()
                if not pending:
                    break
                def compatibility_key(item):
                    return (item.model_id, tuple(sorted(item.generation_parameters.get("runtime", {}).items())))
                ready_committed = {}
                for active_request, _ in ready:
                    key = compatibility_key(active_request)
                    ready_committed[key] = ready_committed.get(key, 0) + (active_request.estimated_memory_bytes or 0)
                feasible = []
                for candidate in pending:
                    key = compatibility_key(candidate)
                    limit = int(candidate.generation_parameters["runtime"]["budget_bytes"])
                    if ready_committed.get(key, 0) + (candidate.estimated_memory_bytes or 0) <= limit:
                        feasible.append(candidate)
                if not feasible:
                    break
                next_request = self._choose(feasible, "admission")
                request = self.queue.remove(next_request.request_id)
                if request is None:
                    break
                with self._lock:
                    self._active_sessions[request.request_id] = request
                try:
                    self._transition(request, RequestState.ADMITTED)
                    if request.cancel_event.is_set():
                        self._transition(request, RequestState.CANCELLED)
                        with self._lock:
                            self._active_sessions.pop(request.request_id, None)
                        continue
                    session = self.session_factory(request, self)
                    ready.append((request, session))
                except Exception as exc:
                    with self._lock:
                        request.error = str(exc)
                        self._active_sessions.pop(request.request_id, None)
                    self._transition(request, RequestState.CANCELLED if request.cancel_event.is_set() else RequestState.FAILED,
                                     message=str(exc))
            batcher = (self.batch_engine_provider(ready[0][1].engine)
                       if ready and self.batch_engine_provider is not None else self.batch_engine)
            if batcher is not None:
                self._run_batched_iteration(ready, batcher)
                cohort_started = True
                continue
            request, session = self.order_candidates(ready)[0]
            ready.remove((request, session))
            self.record_iteration([(request, session)])
            terminal_state = None
            try:
                if request.cancel_event.is_set():
                    terminal_state = RequestState.CANCELLED
                else:
                    if request.state == RequestState.ADMITTED:
                        self._transition(request, RequestState.PREFILLING)
                        session.prefill()
                    else:
                        session.decode_step()
                    self.update_session(request.request_id, session.snapshot())
                    if request.cancel_event.is_set():
                        terminal_state = RequestState.CANCELLED
                    elif session.done:
                        terminal_state = RequestState.COMPLETED
                    else:
                        ready.append((request, session))
                        continue
            except Exception as exc:
                with self._lock:
                    request.error = str(exc)
                session.state = "Failed"
                terminal_state = RequestState.CANCELLED if request.cancel_event.is_set() else RequestState.FAILED
            finally:
                if not any(item is request for item, _ in ready):
                    try:
                        self.update_session(request.request_id, session.snapshot())
                        session.close()
                    except Exception as exc:
                        with self._lock:
                            request.error = f"session cleanup failed: {exc}"
                        terminal_state = RequestState.FAILED
                    finally:
                        self._transition(request, terminal_state, message=request.error)
                        with self._lock:
                            self._active_sessions.pop(request.request_id, None)
                            self._prune_locked()
                    self._notify(request, "session_released")

    def _finish_batched_session(self, request, session, terminal_state):
        try:
            self.update_session(request.request_id, session.snapshot())
            session.close()
        except Exception as exc:
            with self._lock:
                request.error = f"session cleanup failed: {exc}"
            terminal_state = RequestState.FAILED
        finally:
            self._transition(request, terminal_state, message=request.error)
            with self._lock:
                self._active_sessions.pop(request.request_id, None)
                self._prune_locked()
        self._notify(request, "session_released")

    def _run_batched_iteration(self, ready, batcher=None):
        batcher = batcher or self.batch_engine
        engine = batcher.engine
        eligible = deque(item for item in ready if item[1].engine is engine)
        deferred = [item for item in ready if item[1].engine is not engine]
        selecting_at = time.perf_counter()
        try:
            phase, selected = batcher.select(list(eligible))
        except Exception as exc:
            request, session = eligible.popleft()
            with self._lock:
                request.error = str(exc)
            session.state = "Failed"
            self._finish_batched_session(request, session, RequestState.FAILED)
            ready.clear()
            ready.extend(deferred + list(eligible))
            return
        if not selected:
            request, session = eligible.popleft()
            with self._lock:
                request.error = "no schedulable batch phase for active request"
            session.state = "Failed"
            self._finish_batched_session(request, session, RequestState.FAILED)
            ready.clear()
            ready.extend(deferred + list(eligible))
            return
        selected_ids = {request.request_id for request, _ in selected}
        if phase != "cancel":
            self.record_iteration(selected, time.perf_counter() - selecting_at)
        ready_items = deferred + [item for item in eligible if item[0].request_id not in selected_ids]
        ready.clear()
        ready.extend(ready_items)
        error = None
        if phase != "cancel":
            try:
                if phase == "prefill":
                    for request, _ in selected:
                        self._transition(request, RequestState.PREFILLING)
                batcher.run_iteration(phase, selected)
            except Exception as exc:
                error = str(exc)
        for request, session in selected:
            if error is not None:
                with self._lock:
                    request.error = error
                session.state = "Failed"
            if request.cancel_event.is_set():
                terminal = RequestState.CANCELLED
            elif error is not None:
                terminal = RequestState.FAILED
            elif session.state == "Failed":
                with self._lock:
                    request.error = session.error or "session execution failed"
                terminal = RequestState.FAILED
            elif session.done:
                terminal = RequestState.COMPLETED
            else:
                self.update_session(request.request_id, session.snapshot())
                ready.append((request, session))
                continue
            self._finish_batched_session(request, session, terminal)

    def close(self, wait: bool = True):
        with self._lock:
            self._closed = True
            active = self._active
            active_sessions = list(self._active_sessions.values())
            queued = self.queue.snapshot()
            if active is not None:
                active.cancel_event.set()
            for request in active_sessions:
                request.cancel_event.set()
            for request in queued:
                request.cancel_event.set()
                request.state = RequestState.CANCELLED
                request.timestamps["completed_at"] = time.time()
                request.timestamps["cancelled_at"] = request.timestamps["completed_at"]
        for request in queued:
            self._notify(request, "state_changed", state=RequestState.CANCELLED.value,
                         reason="manager_shutdown")
        self.queue.close()
        if wait:
            self._thread.join()

