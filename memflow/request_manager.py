"""Bounded FIFO admission and lifecycle tracking for inference requests."""

from __future__ import annotations

import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from enum import Enum
from threading import Condition, Event, RLock, Thread
from typing import Callable, Optional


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
    prompt: str = ""
    generated_text: str = ""
    generated_tokens: int = 0
    error: Optional[str] = None
    session_metrics: Optional[dict] = None
    cancel_event: Event = field(default_factory=Event, repr=False, compare=False)

    def __post_init__(self):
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
            "generated_tokens": self.generated_tokens,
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
            "generated_text": self.generated_text,
            "generated_tokens": self.generated_tokens,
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
    """FIFO scheduler that delegates actual inference to a supplied engine callback."""

    def __init__(self, executor: Callable, *, max_queue_capacity: int = 16,
                 max_records: int = 512, on_event: Optional[Callable] = None,
                 session_factory: Optional[Callable] = None, max_concurrent_sessions: int = 1,
                 batch_mode: str = "continuous"):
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

    def _work(self):
        while True:
            request = self.queue.get()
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

    def get(self, request_id: str) -> Optional[dict]:
        with self._lock:
            request = self._records.get(request_id)
            return request.snapshot() if request else None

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
            if not ready:
                cohort_started = False
                request = self.queue.get()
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
                next_request = pending[0]
                first = ready[0][0]
                if (next_request.model_id != first.model_id or
                        next_request.generation_parameters.get("runtime") != first.generation_parameters.get("runtime")):
                    break
                limit = int(first.generation_parameters["runtime"]["budget_bytes"])
                if self.batch_engine is not None:
                    manager = self.batch_engine.engine.adapter.memory_manager
                    limit = min(limit, manager.budget_bytes - manager.reserved_bytes)
                committed = sum(item.estimated_memory_bytes or 0 for item, _ in ready)
                if committed + (next_request.estimated_memory_bytes or 0) > limit:
                    break
                request = self.queue.get_nowait()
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
            if self.batch_engine is not None:
                self._run_batched_iteration(ready)
                cohort_started = True
                continue
            request, session = ready.popleft()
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

    def _run_batched_iteration(self, ready):
        batcher = self.batch_engine
        try:
            phase, selected = batcher.select(list(ready))
        except Exception as exc:
            request, session = ready.popleft()
            with self._lock:
                request.error = str(exc)
            session.state = "Failed"
            self._finish_batched_session(request, session, RequestState.FAILED)
            return
        if not selected:
            request, session = ready.popleft()
            with self._lock:
                request.error = "no schedulable batch phase for active request"
            session.state = "Failed"
            self._finish_batched_session(request, session, RequestState.FAILED)
            return
        selected_ids = {request.request_id for request, _ in selected}
        ready_items = [item for item in ready if item[0].request_id not in selected_ids]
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

