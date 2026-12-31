"""Isolated incremental generation state over one shared GPT-2 adapter."""

import secrets
import time
import uuid
from threading import Event, RLock
from typing import Callable, Optional

import torch

from .kv_cache import KVCacheManager


class InferenceSession:
    """One prompt, sampler, and KV history. A shared engine serializes forward passes."""

    def __init__(self, engine, input_ids: torch.Tensor, max_new_tokens: int, *,
                 attention_mask=None, temperature: float = 1.0, top_k: int = 0,
                 top_p: float = 1.0, seed: Optional[int] = None,
                 session_id: Optional[str] = None, stop_event: Optional[Event] = None,
                 on_token: Optional[Callable] = None, on_close: Optional[Callable] = None):
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must be a non-empty [batch, sequence] tensor")
        if input_ids.shape[0] != 1:
            raise ValueError("concurrent sessions currently require batch size one")
        if temperature <= 0 or top_k < 0 or not 0 < top_p <= 1 or seed is not None and seed < 0:
            raise ValueError("invalid generation parameters")
        self.engine = engine
        self.session_id = session_id or uuid.uuid4().hex
        self.stop_event = stop_event or Event()
        self.on_token = on_token
        self.on_close = on_close
        self.max_new_tokens = max_new_tokens
        self.temperature, self.top_k, self.top_p = temperature, top_k, top_p
        self.sample = temperature != 1.0 or top_k > 0 or top_p < 1.0 or seed is not None
        self.generator = torch.Generator(device="cpu").manual_seed(seed if seed is not None else secrets.randbits(63))
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape or not torch.all((attention_mask == 0) | (attention_mask == 1)):
                raise ValueError("attention_mask must contain one 0/1 value per input token")
            valid = input_ids[0][attention_mask[0].bool()]
            if valid.numel() == 0:
                raise ValueError("attention_mask must retain at least one token")
            input_ids = valid.unsqueeze(0)
            attention_mask = torch.ones_like(input_ids)
        engine._validate_context(input_ids, max_new_tokens)
        self.input_ids = input_ids.detach().clone()
        self.attention_mask = attention_mask.detach().clone() if attention_mask is not None else None
        self.result = None
        self._logits = None
        self._last_token = None
        self.generated_tokens = 0
        self.token_position = int(self.input_ids.shape[1])
        self.peak_kv_resident_bytes = 0
        self.prefix_reused_tokens = 0
        self._prefill_cursor = 0
        self._prepared_tokens = 0
        self.created_at = time.time()
        self.started_at = None
        self.first_token_at = None
        self.completed_at = None
        self.state = "Admitted"
        self.error = None
        self._lock = RLock()
        self._closed = False
        self.kv_cache = None
        adapter = engine.adapter
        if engine.config.kv_cache:
            self.kv_cache = KVCacheManager(adapter.storage,
                engine.config.kv_budget_bytes or adapter.memory_manager.budget_bytes,
                engine.config.kv_block_size, "lru", adapter.memory_manager,
                sequence_id=self.session_id)

    @property
    def done(self):
        return self.state in {"Completed", "Cancelled", "Failed"}

    def prefill(self, max_query_tokens=None):
        with self.engine._execution_lock:
            while self.state in {"Admitted", "Prefilling"}:
                prepared = self.prepare_prefill_chunk(max_query_tokens)
                if prepared is None:
                    return
                inputs, mask = prepared
                logits = self.engine.adapter.forward(inputs, mask, kv_cache=self.kv_cache)
                self.finish_prefill(logits[:, -1:, :])
                if max_query_tokens is not None:
                    return

    def begin_prefill(self):
        return self.prepare_prefill_chunk(None)

    @property
    def prefill_remaining_tokens(self):
        with self._lock:
            return max(0, int(self.input_ids.shape[1]) - self._prefill_cursor) if self.input_ids is not None else 0

    def prepare_prefill_chunk(self, max_query_tokens=None):
        with self.engine._execution_lock, self._lock:
            if self.state not in {"Admitted", "Prefilling"} or self.stop_event.is_set():
                return None
            if self._prepared_tokens:
                raise RuntimeError("finish the current prefill chunk before preparing another")
            if max_query_tokens is not None and max_query_tokens < 1:
                raise ValueError("prefill query budget must be positive")
            if self.state == "Admitted":
                self.state = "Prefilling"
                self.started_at = time.time()
                adapter = self.engine.adapter
                self.result = adapter.backend.materialize(self.input_ids)
                self.attention_mask = (adapter.backend.materialize(self.attention_mask)
                                       if self.attention_mask is not None else None)
                prefix = self.engine.prefix_cache
                if prefix is not None and prefix.enabled and self.kv_cache is not None:
                    self.prefix_reused_tokens = prefix.lookup(self.input_ids[0].tolist(), self.kv_cache,
                                                               self.engine._prefix_identity)
                    self._prefill_cursor = self.prefix_reused_tokens
                    if self.prefix_reused_tokens:
                        self.engine._emit("prefix_hit", request_id=self.session_id,
                                          reused_tokens=self.prefix_reused_tokens)
            remaining = self.prefill_remaining_tokens
            if self.kv_cache is None and max_query_tokens is not None and remaining > max_query_tokens:
                raise ValueError("chunked prefill requires KV caching")
            count = min(remaining, max_query_tokens) if max_query_tokens is not None else remaining
            end = self._prefill_cursor + count
            self._prepared_tokens = count
            mask = (torch.ones((1, end), dtype=torch.long, device=self.result.device)
                    if self.kv_cache is not None else self.attention_mask)
            return self.result[:, self._prefill_cursor:end], mask

    def finish_prefill(self, logits):
        with self.engine._execution_lock, self._lock:
            if self.state != "Prefilling":
                raise RuntimeError("session is not prefilling")
            if not self._prepared_tokens:
                raise RuntimeError("no prefill chunk is pending")
            self._prefill_cursor += self._prepared_tokens
            self._prepared_tokens = 0
            self._observe_kv()
            if self.prefill_remaining_tokens:
                return
            self._logits = logits.detach().clone()
            prefix = self.engine.prefix_cache
            if prefix is not None and prefix.enabled and self.kv_cache is not None:
                prefix.try_insert(self.input_ids[0].tolist(), self.kv_cache,
                                  self.engine._prefix_identity)
            self.state = "Decoding"

    @property
    def has_pending_logits(self):
        with self._lock:
            return self._logits is not None

    def decode_inputs(self):
        with self.engine._execution_lock, self._lock:
            if self.state != "Decoding" or self.stop_event.is_set():
                return None
            if self._logits is not None:
                return None
            current = self._last_token if self.kv_cache is not None else self.result
            mask = self.attention_mask
            if self.kv_cache is not None and mask is None:
                mask = torch.ones_like(self.result, dtype=torch.long)
            return current, mask

    def decode_step(self):
        with self.engine._execution_lock:
            if self.stop_event.is_set() or self.done:
                return None
            if self.state != "Decoding":
                raise RuntimeError("prefill the session before decoding")
            if self._logits is None:
                prepared = self.decode_inputs()
                if prepared is None:
                    return None
                current, mask = prepared
                logits = self.engine.adapter.forward(current, mask, kv_cache=self.kv_cache)
                return self.consume_logits(logits[:, -1:, :])
            return self.consume_logits(self._logits)

    def consume_logits(self, logits):
        with self.engine._execution_lock, self._lock:
            if self.stop_event.is_set() or self.done:
                return None
            adapter = self.engine.adapter
            self._observe_kv()
            next_token = adapter.sample_next(logits, self.temperature, self.top_k,
                                             self.top_p, self.generator, self.sample)
            self._logits = None
            self._last_token = next_token
            self.result = torch.cat((self.result, next_token), dim=1)
            if self.attention_mask is not None:
                self.attention_mask = torch.cat((self.attention_mask,
                    torch.ones_like(next_token, dtype=self.attention_mask.dtype)), dim=1)
            adapter.backend.synchronize()
            self.generated_tokens += 1
            self.token_position += 1
            if self.first_token_at is None:
                self.first_token_at = time.time()
                if self.engine.prefix_cache is not None and self.engine.prefix_cache.enabled:
                    self.engine.prefix_cache.observe_ttft(self.prefix_reused_tokens,
                                                           self.first_token_at - self.started_at)
            token_id = int(next_token[0, 0])
            if self.generated_tokens >= self.max_new_tokens:
                self.state = "Completed"
                self.completed_at = time.time()
            if self.on_token is not None:
                self.on_token(token_id, self.generated_tokens,
                              time.time() - self.started_at, self.first_token_at - self.started_at)
            return token_id

    def _observe_kv(self):
        if self.kv_cache is not None:
            self.peak_kv_resident_bytes = max(self.peak_kv_resident_bytes,
                                              self.kv_cache.resident_bytes)

    def snapshot(self):
        with self._lock:
            end = self.completed_at or time.time()
            started = self.started_at
            kv = self.kv_cache
            adapter = self.engine.adapter
            return {"session_id": self.session_id, "state": self.state,
                    "error": self.error,
                    "generated_tokens": self.generated_tokens,
                    "prefix_reused_tokens": self.prefix_reused_tokens,
                    "prefill_remaining_tokens": self.prefill_remaining_tokens,
                    "token_position": self.token_position,
                    "execution_seconds": max(0.0, end - started) if started else None,
                    "time_to_first_token_seconds": self.first_token_at - started if self.first_token_at and started else None,
                    "tokens_per_second": (self.generated_tokens - 1) / max(end - self.first_token_at, 1e-9)
                    if self.generated_tokens > 1 and self.first_token_at else None,
                    "kv_logical_bytes": kv.logical_bytes if kv else 0,
                    "kv_resident_bytes": kv.resident_bytes if kv else 0,
                    "peak_kv_resident_bytes_sampled": self.peak_kv_resident_bytes,
                    "kv_offloaded_bytes": kv.offloaded_bytes if kv else 0,
                    "kv_materialization_live_bytes": kv.materialization_live_bytes if kv else 0,
                    "kv_materialization_peak_bytes": kv.materialization_peak_bytes if kv else 0,
                    "kv_materialization_seconds": kv.materialization_seconds if kv else 0.0,
                    "shared_weight_bytes": adapter.memory_manager.managed_bytes if adapter else None}

    def close(self):
        with self.engine._execution_lock, self._lock:
            if self._closed:
                return
            self._closed = True
            if self.state not in {"Completed", "Failed"}:
                self.state = "Cancelled"
            self.completed_at = self.completed_at or time.time()
            cache = self.kv_cache
            self.kv_cache = None
            self._logits = self._last_token = self.result = self.attention_mask = self.input_ids = None
            try:
                if cache is not None:
                    try:
                        cache.clear()
                    finally:
                        self.engine.adapter.memory_manager.detach_kv_cache(cache)
            finally:
                self.engine._remove_session(self.session_id)
                if self.on_close is not None:
                    callback, self.on_close = self.on_close, None
                    callback()
