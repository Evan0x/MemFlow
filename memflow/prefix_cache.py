"""Exact-token, model-scoped reuse of immutable paged GPT-2 KV prefixes."""

import hashlib
import struct
import time
import uuid
from dataclasses import dataclass
from threading import RLock


def _fingerprints(tokens, block_size):
    digest = hashlib.sha256()
    for offset in range(0, len(tokens) - len(tokens) % block_size, block_size):
        for token in tokens[offset:offset + block_size]:
            digest.update(struct.pack("<q", int(token)))
        yield offset + block_size, digest.digest()


@dataclass
class _Entry:
    identity: str
    tokens: tuple
    cache: object
    keys: tuple
    cost_bytes: int
    last_used: float
    uses: int = 0


class PrefixCacheManager:
    """Bounded index over existing KV block tables; no second tensor store."""

    def __init__(self, compatibility_key, block_size: int, layer_count: int,
                 capacity_bytes: int, *, pool=None, enabled: bool = True):
        if block_size < 1 or layer_count < 1 or capacity_bytes < 0:
            raise ValueError("invalid prefix-cache block size, layers, or capacity")
        self.compatibility_key = compatibility_key
        self.pool = pool
        self.block_size, self.layer_count = block_size, layer_count
        self.capacity_bytes, self.enabled = capacity_bytes, enabled
        self._lock = RLock()
        self._entries = {}
        self._index = {}
        self.lookups = self.hits = self.reused_tokens = 0
        self.avoided_duplicate_block_capacity_bytes = 0
        self.evictions = 0
        self.insert_failures = 0
        self.hit_ttft = []
        self.miss_ttft = []

    def _keys(self, tokens):
        return tuple(_fingerprints(tokens, self.block_size))

    def preview(self, tokens):
        """Read-only longest match for admission scoring; never changes hit metrics."""
        with self._lock:
            if not self.enabled or len(tokens) < self.block_size + 1:
                return 0
            tokens = tuple(int(token) for token in tokens)
            for length, digest in reversed(self._keys(tokens[:-1])):
                if any(self._entries[identity].tokens[:length] == tokens[:length]
                       for identity in self._index.get((length, digest), ())):
                    return length
            return 0

    def lookup(self, tokens, target, compatibility_key):
        """Share the longest exact complete-block prefix, leaving a query token."""
        with self._lock:
            if (not self.enabled or not self.capacity_bytes or compatibility_key != self.compatibility_key
                    or self.pool is not None and target.pool is not self.pool):
                return 0
            self.lookups += 1
            tokens = tuple(int(token) for token in tokens)
            if len(tokens) < self.block_size + 1:
                return 0
            for length, digest in reversed(self._keys(tokens[:-1])):
                candidates = self._index.get((length, digest), ())
                for identity in tuple(candidates):
                    entry = self._entries[identity]
                    if entry.tokens[:length] != tokens[:length]:
                        continue  # A hash alone is never a correctness check.
                    target.share_prefix_from(entry.cache, length)
                    entry.uses += 1
                    entry.last_used = time.monotonic()
                    self.hits += 1
                    self.reused_tokens += length
                    self.avoided_duplicate_block_capacity_bytes += sum(
                        target.pool.block(pid).capacity_bytes for table in target._tables.values() for pid in table)
                    return length
            return 0

    def insert(self, tokens, source, compatibility_key):
        """Keep complete blocks before the final prompt token; never cache logits."""
        with self._lock:
            tokens = tuple(int(token) for token in tokens)
            if (not self.enabled or not self.capacity_bytes or compatibility_key != self.compatibility_key
                    or self.pool is not None and source.pool is not self.pool):
                return False
            length = (len(tokens) - 1) // self.block_size * self.block_size
            if length < self.block_size or source.sequence_length < len(tokens):
                return False
            if len(source._tables) != self.layer_count or any(
                    source._lengths.get(layer) != source.sequence_length for layer in range(self.layer_count)):
                return False
            tokens = tokens[:length]
            keys = self._keys(tokens)
            longest = keys[-1]
            for identity in self._index.get(longest, ()):
                if self._entries[identity].tokens == tokens:
                    return False
            cost = sum(source.pool.block(pid).capacity_bytes
                       for table in source._tables.values() for pid in table[:length // self.block_size])
            if cost > self.capacity_bytes:
                return False
            cache = source.fork_prefix(length, sequence_id=f"prefix-{uuid.uuid4().hex}")
            identity = uuid.uuid4().hex
            entry = _Entry(identity, tokens, cache, keys, cost, time.monotonic())
            self._entries[identity] = entry
            for key in keys:
                self._index.setdefault(key, set()).add(identity)
            self._evict_to_capacity()
            return identity in self._entries

    def _remove(self, identity):
        entry = self._entries.pop(identity)
        for key in entry.keys:
            identities = self._index[key]
            identities.discard(identity)
            if not identities:
                del self._index[key]
        try:
            entry.cache.clear()
        finally:
            if entry.cache.memory_manager is not None:
                entry.cache.memory_manager.detach_kv_cache(entry.cache)

    def try_insert(self, tokens, source, compatibility_key):
        """Keep the cache optional when a retention or cleanup operation fails."""
        try:
            return self.insert(tokens, source, compatibility_key)
        except Exception:
            with self._lock:
                self.insert_failures += 1
            return False

    def _evict_to_capacity(self):
        while sum(entry.cost_bytes for entry in self._entries.values()) > self.capacity_bytes:
            now = time.monotonic()
            victim = min(self._entries.values(), key=lambda entry:
                         (1 + entry.uses) / ((1 + now - entry.last_used) * max(1, entry.cost_bytes)))
            self._remove(victim.identity)
            self.evictions += 1

    def observe_ttft(self, reused_tokens: int, seconds: float):
        with self._lock:
            samples = self.hit_ttft if reused_tokens else self.miss_ttft
            samples.append(float(seconds))
            if len(samples) > 256:
                del samples[0]

    def clear(self):
        with self._lock:
            errors = []
            for identity in tuple(self._entries):
                try:
                    self._remove(identity)
                except Exception as exc:
                    errors.append(str(exc))
            if self.pool is not None:
                self.pool.reclaim_free()
            if errors:
                raise RuntimeError("prefix-cache cleanup failed: " + "; ".join(errors))

    def set_enabled(self, enabled: bool):
        with self._lock:
            if not enabled:
                self.clear()
            self.enabled = bool(enabled)

    def snapshot(self):
        with self._lock:
            return {"enabled": self.enabled, "capacity_bytes": self.capacity_bytes,
                    "entries": len(self._entries),
                    "retained_logical_capacity_bytes": sum(entry.cost_bytes for entry in self._entries.values()),
                    "lookups": self.lookups, "hits": self.hits,
                    "hit_rate": self.hits / self.lookups if self.lookups else None,
                    "reused_tokens": self.reused_tokens,
                    "avoided_prefill_forward_tokens": self.reused_tokens,
                    "avoided_duplicate_block_capacity_bytes": self.avoided_duplicate_block_capacity_bytes,
                    "shared_resident_capacity_avoided_bytes":
                    self.pool.snapshot()["shared_resident_capacity_avoided_bytes"] if self.pool else None,
                    "measured_rss_savings_bytes": None,
                    "evictions": self.evictions,
                    "insert_failures": self.insert_failures,
                    "mean_hit_ttft_seconds": sum(self.hit_ttft) / len(self.hit_ttft) if self.hit_ttft else None,
                    "mean_miss_ttft_seconds": sum(self.miss_ttft) / len(self.miss_ttft) if self.miss_ttft else None}
