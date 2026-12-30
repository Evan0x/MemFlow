"""Validated configuration and declarative optimization profiles."""

from dataclasses import asdict, dataclass, fields
from typing import Optional


PROFILES = ("balanced", "memory-saving", "low-latency", "custom")
_PROFILE_OVERRIDES = {
    "balanced": {},
    "memory-saving": {"budget_bytes": 128 * 1024 * 1024, "policy": "adaptive",
                      "kv_cache": True, "kv_budget_bytes": 32 * 1024 * 1024,
                      "quantization": "int8", "quantization_enabled": True,
                      "predictive_scheduling": True, "scheduling_lookahead": 2,
                      "dynamic_budget": True,
                      "min_budget_bytes": 64 * 1024 * 1024,
                      "max_budget_bytes": 128 * 1024 * 1024},
    "low-latency": {"budget_bytes": 512 * 1024 * 1024, "policy": "lru",
                    "prefetch_depth": 2, "scheduling_lookahead": 2,
                    "prefetch_enabled": True, "predictive_scheduling": True,
                    "kv_cache": True, "kv_budget_bytes": 128 * 1024 * 1024},
    "custom": {},
}


@dataclass(frozen=True)
class EngineConfig:
    profile: str = "balanced"
    budget_bytes: int = 256 * 1024 * 1024
    policy: str = "adaptive"
    prefetch_depth: int = 0
    scheduling_lookahead: int = 0
    prefetch_enabled: bool = False
    predictive_scheduling: bool = False
    kv_cache: bool = False
    kv_block_size: int = 16
    kv_budget_bytes: Optional[int] = None
    prefix_cache_enabled: bool = False
    prefix_cache_capacity_bytes: int = 64 * 1024 * 1024
    quantization: str = "fp32"
    quantization_enabled: bool = False
    device: str = "cpu"
    dynamic_budget: bool = False
    min_budget_bytes: Optional[int] = None
    max_budget_bytes: Optional[int] = None
    budget_cooldown_seconds: float = 5.0
    budget_smoothing: float = 0.25

    def __post_init__(self):
        if self.profile not in PROFILES:
            raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
        if self.policy not in {"fifo", "lru", "lfu", "adaptive"}:
            raise ValueError("policy must be fifo, lru, lfu, or adaptive")
        if self.device not in {"cpu", "mps", "auto"}:
            raise ValueError("device must be cpu, mps, or auto")
        if self.quantization not in {"fp32", "fp16", "int8"}:
            raise ValueError("quantization must be fp32, fp16, or int8")
        if self.budget_bytes <= 0 or self.kv_block_size <= 0 or self.kv_budget_bytes is not None and self.kv_budget_bytes <= 0:
            raise ValueError("cache budgets and KV block size must be positive")
        if self.prefix_cache_capacity_bytes < 0 or self.prefix_cache_enabled and (not self.kv_cache or self.prefix_cache_capacity_bytes == 0):
            raise ValueError("prefix caching requires KV caching and positive prefix-cache capacity")
        if not 0 <= self.prefetch_depth <= 12 or not 0 <= self.scheduling_lookahead <= 12:
            raise ValueError("prefetch depth and scheduling lookahead must be between 0 and 12")
        if self.prefetch_enabled and (self.prefetch_depth == 0 or not self.predictive_scheduling):
            raise ValueError("prefetch requires positive depth and predictive scheduling")
        if self.predictive_scheduling and self.scheduling_lookahead == 0:
            raise ValueError("predictive scheduling requires positive lookahead")
        if self.budget_cooldown_seconds < 0 or not 0 < self.budget_smoothing <= 1:
            raise ValueError("budget cooldown must be nonnegative and smoothing in (0, 1]")
        minimum = self.min_budget_bytes or self.budget_bytes
        maximum = self.max_budget_bytes or self.budget_bytes
        if not 0 < minimum <= self.budget_bytes <= maximum:
            raise ValueError("minimum budget <= initial budget <= maximum budget is required")

    @classmethod
    def for_profile(cls, profile: str = "balanced", **overrides):
        if profile not in PROFILES:
            raise ValueError(f"unknown optimization profile: {profile}")
        return cls(profile=profile, **(_PROFILE_OVERRIDES[profile] | overrides))

    @classmethod
    def from_mapping(cls, values):
        names = {item.name for item in fields(cls)}
        unknown = set(values) - names
        if unknown:
            raise ValueError(f"unknown engine settings: {', '.join(sorted(unknown))}")
        values = dict(values)
        profile = values.pop("profile", "balanced")
        return cls.for_profile(profile, **values)

    def updated(self, updates):
        names = {item.name for item in fields(self)}
        unknown = set(updates) - names
        if unknown:
            raise ValueError(f"unknown engine settings: {', '.join(sorted(unknown))}")
        updates = dict(updates)
        profile = updates.get("profile", self.profile)
        base = (type(self).for_profile(profile).to_dict() if "profile" in updates else self.to_dict())
        base.update(updates)
        if "prefetch_depth" in updates and "prefetch_enabled" not in updates:
            base["prefetch_enabled"] = updates["prefetch_depth"] > 0
            if base["prefetch_enabled"] and "predictive_scheduling" not in updates:
                base["predictive_scheduling"] = True
        if "prefetch_depth" in updates and "scheduling_lookahead" not in updates and updates["prefetch_depth"] > 0:
            base["scheduling_lookahead"] = updates["prefetch_depth"]
        if "predictive_scheduling" in updates and not updates["predictive_scheduling"] and "prefetch_enabled" not in updates:
            base["prefetch_enabled"] = False
        if "quantization" in updates and "quantization_enabled" not in updates:
            base["quantization_enabled"] = updates["quantization"] != "fp32"
        return type(self)(**base)

    @property
    def effective_quantization(self):
        return self.quantization if self.quantization_enabled else "fp32"

    def to_dict(self):
        return asdict(self)
