"""Request-level scheduling policies, independent of tensor prefetch scheduling."""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass


POLICIES = ("fifo", "shortest-job", "priority", "fair", "adaptive")


@dataclass(frozen=True)
class RequestSchedulingContext:
    memory_budget_bytes: int
    prefix_lookup: object = None
    max_wait_seconds: float = 30.0
    aging_seconds: float = 10.0
    token_scale: int = 1


class RequestSchedulingPolicy(ABC):
    name = "policy"

    def __init__(self, coefficients=None):
        defaults = {"wait": 1.0, "remaining": 1.0, "memory": 1.0,
                    "prefix": 1.0, "priority": 1.0, "service": 1.0}
        if coefficients is not None:
            if set(coefficients) - set(defaults) or any(
                    not isinstance(value, (int, float)) or not 0 <= value <= 100
                    for value in coefficients.values()):
                raise ValueError("request scheduling coefficients must be in [0, 100] and use known names")
            defaults.update(coefficients)
        self.coefficients = defaults

    def _features(self, request, now, context):
        parameters = request.generation_parameters
        remaining_new = max(0, int(parameters.get("max_new_tokens", 1)) - request.generated_tokens)
        prompt_remaining = len(request.input_tokens) if request.state.value in {"Queued", "Admitted"} else 0
        if request.session_metrics:
            prompt_remaining = int(request.session_metrics.get("prefill_remaining_tokens", prompt_remaining))
        remaining = remaining_new + prompt_remaining
        last = getattr(request, "last_scheduled_at", None) or request.timestamps.get("queued_at", request.created_at)
        wait = max(0.0, now - last)
        prefix = 0
        if (self.name == "adaptive" and request.state.value in {"Queued", "Admitted"}
                and context.prefix_lookup is not None and prompt_remaining):
            prefix = min(prompt_remaining, int(context.prefix_lookup(request)))
        return {"wait": min(1.0, wait / max(context.aging_seconds, 1e-6)),
                "remaining": min(1.0, remaining / max(1, context.token_scale)),
                "memory": min(1.0, (request.estimated_memory_bytes or 0) / max(1, context.memory_budget_bytes)),
                "prefix": prefix / max(1, len(request.input_tokens)),
                "priority": min(1.0, max(0.0, request.priority / 10.0)),
                "service": min(1.0, getattr(request, "service_count", 0) / max(1, remaining + 1)),
                "remaining_tokens": remaining, "wait_seconds": wait}

    @abstractmethod
    def score(self, features):
        """Higher scores receive earlier service."""

    def rank(self, candidates, context, now=None):
        now = time.time() if now is None else now
        scored = [(request, self._features(request, now, context)) for request in candidates]
        overdue = [(request, features) for request, features in scored
                   if features["wait_seconds"] >= context.max_wait_seconds]
        if overdue:
            # The oldest eligible request wins a hard aging boundary.
            selected = max(overdue, key=lambda item: (item[1]["wait_seconds"], -item[0].created_at))
            return selected[0], {"score": None, "reason": "aging_limit", "features": selected[1]}
        selected = max(scored, key=lambda item: (self.score(item[1]), -item[0].created_at))
        return selected[0], {"score": self.score(selected[1]), "reason": self.name,
                             "features": selected[1]}


class FIFORequestPolicy(RequestSchedulingPolicy):
    name = "fifo"

    def score(self, features):
        return features["wait_seconds"]


class ShortestEstimatedJobFirstPolicy(RequestSchedulingPolicy):
    name = "shortest-job"

    def score(self, features):
        return -features["remaining_tokens"]


class PriorityPolicy(RequestSchedulingPolicy):
    name = "priority"

    def score(self, features):
        return features["priority"]


class FairAgingPolicy(RequestSchedulingPolicy):
    name = "fair"

    def score(self, features):
        c = self.coefficients
        return c["wait"] * features["wait"] + c["priority"] * features["priority"] - c["service"] * features["service"]


class AdaptiveRequestPolicy(RequestSchedulingPolicy):
    name = "adaptive"

    def score(self, features):
        c = self.coefficients
        return (c["wait"] * features["wait"] + c["priority"] * features["priority"]
                + c["prefix"] * features["prefix"] - c["remaining"] * features["remaining"]
                - c["memory"] * features["memory"] - c["service"] * features["service"])


def make_request_policy(name="fifo", coefficients=None):
    if isinstance(name, RequestSchedulingPolicy):
        return name
    classes = {item.name: item for item in (FIFORequestPolicy, ShortestEstimatedJobFirstPolicy,
               PriorityPolicy, FairAgingPolicy, AdaptiveRequestPolicy)}
    try:
        return classes[name](coefficients)
    except KeyError as exc:
        raise ValueError(f"unknown request policy: {name}") from exc
