"""Iteration scheduler and genuine padded GPT-2 batch forwards."""

import time
from threading import RLock
from typing import Callable, Optional

import psutil
import torch
from torch.nn import functional as F


class ContinuousBatchingEngine:
    """Run prefill and decode iterations over one shared model adapter.

    Modes: continuous admission, fixed cohort (static), and serial baseline.
    One worker owns iteration ordering; model forwards remain serialized.
    """

    def __init__(self, engine, *, mode: str = "continuous", max_batch_size: int = 2,
                 token_budget: int = 2048, on_event: Optional[Callable] = None,
                 prefill_token_budget: Optional[int] = None, decode_token_budget: Optional[int] = None,
                 request_selector: Optional[Callable] = None):
        if mode not in {"continuous", "static", "sequential"}:
            raise ValueError("batch mode must be continuous, static, or sequential")
        if max_batch_size < 1 or token_budget < 1:
            raise ValueError("batch size and token budget must be positive")
        self.engine, self.mode = engine, mode
        self.max_batch_size = 1 if mode == "sequential" else int(max_batch_size)
        self.token_budget = int(token_budget)
        self.prefill_token_budget = int(prefill_token_budget or token_budget)
        self.decode_token_budget = int(decode_token_budget or token_budget)
        if self.prefill_token_budget < 1 or self.decode_token_budget < 1:
            raise ValueError("prefill and decode token budgets must be positive")
        self.on_event = on_event
        self.request_selector = request_selector
        self._lock = RLock()
        self.iterations = 0
        self.prefill_batches = 0
        self.decode_batches = 0
        self.sample_iterations = 0
        self.model_forward_calls = 0
        self.batched_forward_calls = 0
        self.total_generated_tokens = 0
        self.useful_query_tokens = 0
        self.padded_query_tokens = 0
        self.useful_context_slots = 0
        self.padded_context_slots = 0
        self.peak_batch_size = 0
        self.active_seconds = 0.0
        self.scheduling_overhead_seconds = 0.0
        self._last_model_phase = None
        self.last_batch = None

    def select(self, ready):
        """Choose one phase and a capacity-safe cohort in FIFO order."""
        started = time.perf_counter()
        cancelled = [item for item in ready if item[0].cancel_event.is_set()]
        if cancelled:
            with self._lock:
                self.scheduling_overhead_seconds += time.perf_counter() - started
            return "cancel", cancelled[:self.max_batch_size]
        prefill = [item for item in ready if item[0].state.value in {"Admitted", "Prefilling"}]
        sample = [item for item in ready if item[1].has_pending_logits]
        decode = [item for item in ready if item[0].state.value == "Decoding"
                  and not item[1].has_pending_logits]
        if sample:
            phase, candidates = "sample", sample
        elif prefill and decode:
            phase = "decode" if self._last_model_phase == "prefill" else "prefill"
            candidates = decode if phase == "decode" else prefill
        elif prefill:
            phase, candidates = "prefill", prefill
        else:
            phase, candidates = "decode", decode
        if self.request_selector is not None and candidates:
            candidates = self.request_selector(candidates)
        selected = []
        max_context = 0
        max_query = 0
        committed = 0
        query_used = 0
        phase_budget = self.prefill_token_budget if phase == "prefill" else self.decode_token_budget
        manager = self.engine.adapter.memory_manager
        limit = manager.budget_bytes - manager.reserved_bytes
        for request, session in candidates:
            if len(selected) >= self.max_batch_size:
                break
            context = session.token_position
            query = (min(session.prefill_remaining_tokens, phase_budget - query_used) if phase == "prefill"
                     else session.token_position if session.kv_cache is None else 1)
            if phase == "sample":
                query = 0
            if phase != "sample" and query < 1:
                break
            proposed_context = max(max_context, context)
            proposed_query = max(max_query, query)
            slots = (len(selected) + 1) * proposed_context
            estimate = committed + (request.estimated_memory_bytes or 0)
            attention_bytes = (len(selected) + 1) * int(self.engine.adapter.config.n_head) * proposed_query * proposed_context * 4
            if phase != "sample" and (slots > self.token_budget or estimate > limit or
                                       query_used + query > phase_budget or
                                       attention_bytes > psutil.virtual_memory().available // 4):
                if not selected:
                    raise MemoryError("request exceeds current batch token or memory capacity")
                break
            selected.append((request, session))
            committed, max_context, max_query = estimate, proposed_context, proposed_query
            query_used += query
        with self._lock:
            self.scheduling_overhead_seconds += time.perf_counter() - started
        return phase, selected

    def run_iteration(self, phase, items):
        if not items:
            return
        with self._lock:
            self.last_batch = {"phase": phase, "request_ids": [request.request_id for request, _ in items],
                               "model_id": items[0][0].model_id, "batch_size": len(items),
                               "timestamp": time.time()}
        started = time.perf_counter()
        generated_before = sum(session.generated_tokens for _, session in items)
        processed = []
        with self.engine._execution_lock:
            if phase == "sample":
                for _, session in items:
                    if not session.stop_event.is_set():
                        try:
                            session.decode_step()  # Samples stored prefill logits; no model forward.
                            processed.append(session)
                        except Exception as exc:
                            session.state, session.error = "Failed", str(exc)
            elif self.mode == "sequential":
                session = items[0][1]
                if not session.stop_event.is_set():
                    if phase == "prefill":
                        before = session.kv_cache.sequence_length if session.kv_cache is not None else 0
                        session.prefill(max_query_tokens=self.prefill_token_budget)
                        context_length = session.kv_cache.sequence_length if session.kv_cache is not None else session.token_position
                        query_length = context_length - before
                    elif phase == "decode":
                        query_length = session.token_position if session.kv_cache is None else 1
                        context_length = session.token_position
                        session.decode_step()
                    processed.append(session)
                    self._count_padding(1, query_length, [query_length], [context_length])
            elif phase == "prefill":
                processed = self._prefill(items)
            elif phase == "decode":
                processed = self._decode(items)
        generated = sum(session.generated_tokens for _, session in items) - generated_before
        elapsed = time.perf_counter() - started
        with self._lock:
            self.iterations += 1
            self.active_seconds += elapsed
            self.total_generated_tokens += generated
            if phase == "sample":
                self.sample_iterations += 1
            elif phase in {"prefill", "decode"} and processed:
                self._last_model_phase = phase
                self.peak_batch_size = max(self.peak_batch_size, len(processed))
                self.model_forward_calls += 1
                self.batched_forward_calls += int(len(processed) > 1 and self.mode != "sequential")
                if phase == "prefill":
                    self.prefill_batches += 1
                else:
                    self.decode_batches += 1
        if self.on_event is not None:
            self.on_event({"phase": phase, "batch_size": len(processed), "generated_tokens": generated,
                           "duration_seconds": elapsed,
                           "request_ids": [request.request_id for request, session in items if session in processed]})

    def _prefill(self, items):
        remaining = self.prefill_token_budget
        pairs = []
        for _, session in items:
            if session.stop_event.is_set():
                continue
            size = min(session.prefill_remaining_tokens, remaining)
            if size < 1:
                break
            prepared = session.prepare_prefill_chunk(size)
            if prepared is not None:
                pairs.append((session, prepared))
                remaining -= prepared[0].shape[1]
        pairs = [(session, prepared) for session, prepared in pairs if prepared is not None]
        if not pairs:
            return []
        sessions = [session for session, _ in pairs]
        prepared = [item for _, item in pairs]
        inputs = [item[0] for item in prepared]
        masks = [item[1] for item in prepared]
        lengths = [item.shape[1] for item in inputs]
        width = max(lengths)
        device = inputs[0].device
        padded = torch.cat([F.pad(item, (0, width - length)) for item, length in zip(inputs, lengths)])
        contexts = [session.kv_cache.sequence_length + length if session.kv_cache is not None else length
                    for session, length in zip(sessions, lengths)]
        context_width = max(contexts)
        attention = torch.cat([F.pad(mask if mask is not None else torch.ones((1, context), dtype=torch.long, device=device),
                                     (0, context_width - context))
                               for mask, context in zip(masks, contexts)])
        positions = torch.cat([F.pad(torch.arange(context - length, context, device=device).unsqueeze(0),
                                     (0, width - length)) for context, length in zip(contexts, lengths)])
        logits = self.engine.adapter.forward_batch(padded, attention, positions,
                                                    [session.kv_cache for session in sessions], lengths)
        for row, session in enumerate(sessions):
            try:
                session.finish_prefill(logits[row:row + 1])
            except Exception as exc:
                session.state, session.error = "Failed", str(exc)
        self._count_padding(len(sessions), width, lengths, contexts)
        return sessions

    def _decode(self, items):
        pairs = [(session, session.decode_inputs()) for _, session in items if not session.stop_event.is_set()]
        pairs = [(session, prepared) for session, prepared in pairs if prepared is not None]
        if not pairs:
            return []
        sessions = [session for session, _ in pairs]
        prepared = [item for _, item in pairs]
        inputs = [item[0] for item in prepared]
        masks = [item[1] for item in prepared]
        lengths = [item.shape[1] for item in inputs]
        context_lengths = [session.kv_cache.sequence_length + length if session.kv_cache is not None else length
                           for session, length in zip(sessions, lengths)]
        width, context_width = max(lengths), max(context_lengths)
        device = inputs[0].device
        padded = torch.cat([F.pad(item, (0, width - length)) for item, length in zip(inputs, lengths)])
        attention = torch.cat([F.pad(mask if mask is not None else torch.ones((1, context), dtype=torch.long, device=device),
                                     (0, context_width - context))
                               for mask, context in zip(masks, context_lengths)])
        positions = torch.cat([F.pad(torch.arange(context - length, context, device=device).unsqueeze(0),
                                     (0, width - length)) for context, length in zip(context_lengths, lengths)])
        logits = self.engine.adapter.forward_batch(padded, attention, positions,
                                                    [session.kv_cache for session in sessions], lengths)
        for row, session in enumerate(sessions):
            try:
                session.consume_logits(logits[row:row + 1])
            except Exception as exc:
                session.state, session.error = "Failed", str(exc)
        self._count_padding(len(sessions), width, lengths, context_lengths)
        return sessions

    def _count_padding(self, batch, query_width, lengths, context_lengths):
        with self._lock:
            self.useful_query_tokens += sum(lengths)
            self.padded_query_tokens += batch * query_width - sum(lengths)
            self.useful_context_slots += sum(context_lengths)
            self.padded_context_slots += batch * max(context_lengths) - sum(context_lengths)

    def snapshot(self):
        with self._lock:
            query_total = self.useful_query_tokens + self.padded_query_tokens
            context_total = self.useful_context_slots + self.padded_context_slots
            return {"mode": self.mode, "max_batch_size": self.max_batch_size,
                    "token_budget": self.token_budget, "iterations": self.iterations,
                    "prefill_token_budget": self.prefill_token_budget,
                    "decode_token_budget": self.decode_token_budget,
                    "prefill_batches": self.prefill_batches, "decode_batches": self.decode_batches,
                    "sample_iterations": self.sample_iterations,
                    "model_forward_calls": self.model_forward_calls,
                    "batched_forward_calls": self.batched_forward_calls,
                    "peak_batch_size": self.peak_batch_size,
                    "query_utilization": self.useful_query_tokens / query_total if query_total else None,
                    "context_utilization": self.useful_context_slots / context_total if context_total else None,
                    "aggregate_tokens_per_second": self.total_generated_tokens / (self.active_seconds + self.scheduling_overhead_seconds)
                    if self.active_seconds + self.scheduling_overhead_seconds else None,
                    "generated_tokens": self.total_generated_tokens,
                    "last_batch": dict(self.last_batch) if self.last_batch else None,
                    "active_seconds": self.active_seconds,
                    "scheduling_overhead_seconds": self.scheduling_overhead_seconds}
