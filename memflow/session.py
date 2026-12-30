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
                 on_token: Optional[Callable] = None):
        engine._validate_context(input_ids, max_new_tokens)
        if input_ids.shape[0] != 1:
            raise ValueError("concurrent sessions currently require batch size one")
        if temperature <= 0 or top_k < 0 or not 0 < top_p <= 1 or seed is not None and seed < 0:
            raise ValueError("invalid generation parameters")
        self.engine = engine
        self.session_id = session_id or uuid.uuid4().hex
        self.stop_event = stop_event or Event()
        self.on_token = on_token
        self.max_new_tokens = max_new_tokens
        self.temperature, self.top_k, self.top_p = temperature, top_k, top_p
        self.sample = temperature != 1.0 or top_k > 0 or top_p < 1.0 or seed is not None
        self.generator = torch.Generator(device="cpu").manual_seed(seed if seed is not None else secrets.randbits(63))
        self.input_ids = input_ids.detach().clone()
        self.attention_mask = attention_mask.detach().clone() if attention_mask is not None else None
        self.result = None
        self._logits = None
        self._last_token = None
        self.generated_tokens = 0
        self.token_position = int(input_ids.shape[1])
        self.peak_kv_resident_bytes = 0
        self.created_at = time.time()
        self.started_at = None
        self.first_token_at = None
        self.completed_at = None
        self.state = "Admitted"
        self._lock = RLock()
        self._closed = False
        self.kv_cache = None
        adapter = engine.adapter
        if engine.config.kv_cache:
            self.kv_cache = KVCacheManager(adapter.storage,
                engine.config.kv_budget_bytes or adapter.memory_manager.budget_bytes,
                engine.config.kv_block_size, "lru", adapter.memory_manager)

    @property
    def done(self):
        return self.state in {"Completed", "Cancelled", "Failed"}

    def prefill(self):
        with self._lock, self.engine._execution_lock:
            if self.state != "Admitted" or self.stop_event.is_set():
                return
            self.state = "Prefilling"
            self.started_at = time.time()
            adapter = self.engine.adapter
            self.result = adapter.backend.materialize(self.input_ids)
            mask = adapter.backend.materialize(self.attention_mask) if self.attention_mask is not None else None
            self.attention_mask = mask
            self._logits = adapter.forward(self.result, mask, kv_cache=self.kv_cache)[:, -1:, :]
            self._observe_kv()
            self.state = "Decoding"

    def decode_step(self):
        with self._lock, self.engine._execution_lock:
            if self.stop_event.is_set() or self.done:
                return None
            if self.state != "Decoding":
                raise RuntimeError("prefill the session before decoding")
            adapter = self.engine.adapter
            if self._logits is None:
                current = self._last_token if self.kv_cache is not None else self.result
                mask = self.attention_mask
                if self.kv_cache is not None and mask is None:
                    mask = torch.ones_like(self.result, dtype=torch.long)
                self._logits = adapter.forward(current, mask, kv_cache=self.kv_cache)[:, -1:, :]
                self._observe_kv()
            next_token = adapter.sample_next(self._logits, self.temperature, self.top_k,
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
                    "generated_tokens": self.generated_tokens,
                    "token_position": self.token_position,
                    "execution_seconds": max(0.0, end - started) if started else None,
                    "time_to_first_token_seconds": self.first_token_at - started if self.first_token_at and started else None,
                    "tokens_per_second": (self.generated_tokens - 1) / max(end - self.first_token_at, 1e-9)
                    if self.generated_tokens > 1 and self.first_token_at else None,
                    "kv_logical_bytes": kv.logical_bytes if kv else 0,
                    "kv_resident_bytes": kv.resident_bytes if kv else 0,
                    "peak_kv_resident_bytes_sampled": self.peak_kv_resident_bytes,
                    "kv_offloaded_bytes": kv.offloaded_bytes if kv else 0,
                    "shared_weight_bytes": adapter.memory_manager.managed_bytes if adapter else None}

    def close(self):
        with self._lock:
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
