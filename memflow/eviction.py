"""Pluggable, storage-independent tensor eviction policies."""

from abc import ABC, abstractmethod
from typing import Deque, Dict, Optional


class EvictionPolicy(ABC):
    """Select one eligible resident tensor ID, or ``None``."""

    @abstractmethod
    def select_victim(self, records: Dict[str, object], fifo: Deque[str]) -> Optional[str]:
        raise NotImplementedError


def _eligible(records: Dict[str, object], tensor_id: str) -> bool:
    record = records.get(tensor_id)
    return bool(record and getattr(record, "resident") and not getattr(record, "pin_count"))


class FIFOPolicy(EvictionPolicy):
    def select_victim(self, records, fifo):
        return next((item for item in fifo if _eligible(records, item)), None)


class LRUPolicy(EvictionPolicy):
    def select_victim(self, records, fifo):
        candidates = ((key, record) for key, record in records.items() if _eligible(records, key))
        return min(candidates, key=lambda item: item[1].last_access_time or item[1].created_at,
                   default=(None, None))[0]


class LFUPolicy(EvictionPolicy):
    def select_victim(self, records, fifo):
        candidates = ((key, record) for key, record in records.items() if _eligible(records, key))
        return min(candidates, key=lambda item: (item[1].access_count,
                                                  item[1].last_access_time or item[1].created_at),
                   default=(None, None))[0]


def make_policy(policy):
    if isinstance(policy, EvictionPolicy):
        return policy
    try:
        return {"fifo": FIFOPolicy, "lru": LRUPolicy, "lfu": LFUPolicy}[str(policy).lower()]()
    except KeyError as exc:
        raise ValueError("policy must be 'fifo', 'lru', 'lfu', or an EvictionPolicy") from exc
