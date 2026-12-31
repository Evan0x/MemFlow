"""Pydantic schemas for the MemFlow API."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class Metric(BaseModel):
    value: Optional[float] = None
    unit: str
    available: bool = True
    reason: Optional[str] = None


class ConfigUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: Optional[str] = Field(default=None, pattern=r"^gpt2$")
    profile: Optional[str] = Field(default=None, pattern=r"^(balanced|memory-saving|low-latency|custom)$")
    budget_bytes: Optional[int] = Field(default=None, gt=0)
    policy: Optional[str] = Field(default=None, pattern=r"^(fifo|lru|lfu|adaptive)$")
    prefetch_depth: Optional[int] = Field(default=None, ge=0, le=12)
    scheduling_lookahead: Optional[int] = Field(default=None, ge=0, le=12)
    prefetch_enabled: Optional[bool] = None
    predictive_scheduling: Optional[bool] = None
    dynamic_budget: Optional[bool] = None
    quantization_enabled: Optional[bool] = None
    min_budget_bytes: Optional[int] = Field(default=None, gt=0)
    max_budget_bytes: Optional[int] = Field(default=None, gt=0)
    budget_cooldown_seconds: Optional[float] = Field(default=None, ge=0)
    budget_smoothing: Optional[float] = Field(default=None, gt=0, le=1)
    kv_cache: Optional[bool] = None
    kv_block_size: Optional[int] = Field(default=None, ge=1, le=1024)
    kv_budget_bytes: Optional[int] = Field(default=None, gt=0)
    prefix_cache_enabled: Optional[bool] = None
    prefix_cache_capacity_bytes: Optional[int] = Field(default=None, ge=0)
    quantization: Optional[str] = Field(default=None, pattern=r"^(fp32|fp16|int8)$")
    device: Optional[str] = Field(default=None, pattern=r"^(cpu|mps|auto)$")
    telemetry_interval_seconds: Optional[float] = Field(default=None, ge=0.1, le=60)


class InferenceRuntime(BaseModel):
    model_config = ConfigDict(extra="forbid")
    budget_bytes: int = Field(gt=0)
    policy: str = Field(pattern=r"^(fifo|lru|lfu|adaptive)$")
    prefetch_depth: int = Field(ge=0, le=12)
    kv_cache: bool
    kv_block_size: int = Field(ge=1, le=1024)
    kv_budget_bytes: Optional[int] = Field(default=None, gt=0)
    prefix_cache_enabled: Optional[bool] = None
    prefix_cache_capacity_bytes: Optional[int] = Field(default=None, ge=0)
    quantization: str = Field(pattern=r"^(fp32|fp16|int8)$")
    device: Optional[str] = Field(default=None, pattern=r"^(cpu|mps|auto)$")
    profile: Optional[str] = Field(default=None, pattern=r"^(balanced|memory-saving|low-latency|custom)$")
    scheduling_lookahead: Optional[int] = Field(default=None, ge=0, le=12)
    prefetch_enabled: Optional[bool] = None
    predictive_scheduling: Optional[bool] = None
    dynamic_budget: Optional[bool] = None
    quantization_enabled: Optional[bool] = None
    min_budget_bytes: Optional[int] = Field(default=None, gt=0)
    max_budget_bytes: Optional[int] = Field(default=None, gt=0)


class InferenceStart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(default="gpt2", pattern=r"^(gpt2|local:[A-Za-z0-9._-]+)$")
    prompt: str = Field(min_length=1)
    max_new_tokens: int = Field(default=20, ge=1, le=4096)
    temperature: float = Field(default=1.0, gt=0, le=5)
    top_k: int = Field(default=0, ge=0, le=50257)
    top_p: float = Field(default=1.0, gt=0, le=1)
    seed: Optional[int] = Field(default=None, ge=0, le=9223372036854775807)
    runtime: Optional[InferenceRuntime] = None


class RequestSubmission(BaseModel):
    """Request-queue generation input; callers cannot select filesystem paths."""
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(default="gpt2", pattern=r"^(gpt2|local:[A-Za-z0-9._-]+)$")
    prompt: str = Field(min_length=1, max_length=100_000)
    max_new_tokens: int = Field(default=20, ge=1, le=4096)
    temperature: float = Field(default=1.0, gt=0, le=5)
    top_k: int = Field(default=0, ge=0, le=50257)
    top_p: float = Field(default=1.0, gt=0, le=1)
    seed: Optional[int] = Field(default=None, ge=0, le=9223372036854775807)
    priority: int = Field(default=0, ge=0, le=10)
    runtime: Optional[InferenceRuntime] = None


class RequestSchedulingUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy: Optional[str] = Field(default=None, pattern=r"^(fifo|shortest-job|priority|fair|adaptive)$")
    coefficients: Optional[Dict[str, float]] = None
    max_wait_seconds: Optional[float] = Field(default=None, gt=0)
    aging_seconds: Optional[float] = Field(default=None, gt=0)
    prefill_token_budget: Optional[int] = Field(default=None, ge=1)
    decode_token_budget: Optional[int] = Field(default=None, ge=1)


class RequestResponse(BaseModel):
    timestamp: float
    request: Dict[str, Any]


class RequestListResponse(BaseModel):
    timestamp: float
    capacity: int
    queued_count: int
    active_count: int
    completed_count: int
    max_concurrent_sessions: int = 1
    batching: Optional[Dict[str, Any]] = None
    scheduling: Optional[Dict[str, Any]] = None
    active: Optional[Dict[str, Any]] = None
    active_sessions: List[Dict[str, Any]] = []
    queued: List[Dict[str, Any]] = []
    requests: List[Dict[str, Any]] = []


class RequestCancelResponse(BaseModel):
    timestamp: float
    request: Dict[str, Any]
    cancellation_requested: bool


class StatusResponse(BaseModel):
    timestamp: float
    session_id: Optional[str] = None
    status: str
    message: Optional[str] = None


class TelemetryResponse(BaseModel):
    timestamp: float
    session_id: Optional[str] = None
    metrics: Dict[str, Metric]
    registry: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    request_sessions: List[Dict[str, Any]] = []
    kv_pool: Optional[Dict[str, Any]] = None
    prefix_cache: Optional[Dict[str, Any]] = None
    request_scheduling: Optional[Dict[str, Any]] = None
    model_management: Optional[Dict[str, Any]] = None


class SessionResponse(BaseModel):
    timestamp: float
    session: Optional[Dict[str, Any]] = None


class ConfigResponse(BaseModel):
    timestamp: float
    config: Dict[str, Any]


class ConfigFieldCapability(BaseModel):
    editable: bool
    description: str
    requires_restart: bool = True
    choices: Optional[List[Any]] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    nullable: bool = False
    reason: Optional[str] = None


class ConfigCapabilitiesResponse(BaseModel):
    timestamp: float
    fields: Dict[str, ConfigFieldCapability]


class SystemResponse(BaseModel):
    timestamp: float
    system: Dict[str, Any]


class ModelsResponse(BaseModel):
    timestamp: float
    models: List[Dict[str, Any]]
