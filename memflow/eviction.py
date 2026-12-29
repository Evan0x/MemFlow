"""Pluggable, storage-independent tensor eviction policies."""

from abc import ABC, abstractmethod
from typing import Deque, Dict, Optional, Sequence
from time import monotonic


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


class AdaptivePolicy(EvictionPolicy):
    """Cost-aware policy using frequency, reload cost, urgency, and size."""

    def __init__(self, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0,
                 delta: float = 1.0, epsilon: float = 1e-6):
        if min(alpha, beta, gamma, delta) < 0 or epsilon <= 0:
            raise ValueError("coefficients must be non-negative and epsilon positive")
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.delta, self.epsilon = delta, epsilon
        self.reload_costs: Dict[str, float] = {}
        self.execution_order: Sequence[str] = ()
        self.decisions = []
        self.lifetimes = {}
        self.execution_position = 0

    def set_execution_order(self, tensor_ids: Sequence[str]) -> None:
        self.execution_order = tuple(tensor_ids)

    def set_lifetimes(self, lifetimes: Dict[str, object]) -> None:
        self.lifetimes = lifetimes

    def set_execution_position(self, position: int) -> None:
        self.execution_position = position

    def observe_reload(self, tensor_id: str, seconds: float) -> None:
        old = self.reload_costs.get(tensor_id)
        self.reload_costs[tensor_id] = seconds if old is None else old * 0.8 + seconds * 0.2

    def observe_dequantization(self, tensor_id: str, seconds: float) -> None:
        self.reload_costs[tensor_id] = self.reload_costs.get(tensor_id, 0.0) + seconds

    def score(self, tensor_id: str, records: Dict[str, object]) -> float:
        record = records[tensor_id]
        sizes = [r.metadata.logical_size_bytes for r in records.values()]
        max_size = max(sizes, default=1)
        max_frequency = max((r.access_count for r in records.values()), default=1) or 1
        max_cost = max(self.reload_costs.values(), default=1e-9)
        if tensor_id in self.lifetimes:
            lifetime = self.lifetimes[tensor_id]
            distance = max(0, lifetime.first_use - self.execution_position)
            urgency = 1.0 / (distance + 1.0)
        else:
            try:
                position = self.execution_order.index(tensor_id)
                urgency = 1.0 / (position + 1.0)
            except ValueError:
                urgency = 0.0
        frequency = record.access_count / max_frequency
        reload_cost = self.reload_costs.get(tensor_id, 0.0) / max_cost
        normalized_size = record.metadata.logical_size_bytes / max_size
        return (self.alpha * frequency + self.beta * reload_cost + self.gamma * urgency) / ((normalized_size + self.epsilon) ** self.delta)

    def select_victim(self, records, fifo):
        candidates = [key for key in records if _eligible(records, key)]
        if not candidates:
            return None
        scored = {key: self.score(key, records) for key in candidates}
        victim = min(candidates, key=lambda key: scored[key])
        self.decisions.append({"time": monotonic(), "victim": victim, "scores": scored})
        return victim


def make_policy(policy):
    if isinstance(policy, EvictionPolicy):
        return policy
    try:
        return {"fifo": FIFOPolicy, "lru": LRUPolicy, "lfu": LFUPolicy, "adaptive": AdaptivePolicy}[str(policy).lower()]()
    except KeyError as exc:
        raise ValueError("policy must be 'fifo', 'lru', 'lfu', 'adaptive', or an EvictionPolicy") from exc
