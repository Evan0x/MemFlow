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
    budget_bytes: Optional[int] = Field(default=None, gt=0)
    policy: Optional[str] = Field(default=None, pattern=r"^(fifo|lru|lfu|adaptive)$")
    prefetch_depth: Optional[int] = Field(default=None, ge=0, le=12)
    kv_cache: Optional[bool] = None
    kv_block_size: Optional[int] = Field(default=None, ge=1, le=1024)
    kv_budget_bytes: Optional[int] = Field(default=None, gt=0)
    quantization: Optional[str] = Field(default=None, pattern=r"^(fp32|fp16|int8)$")
    telemetry_interval_seconds: Optional[float] = Field(default=None, ge=0.1, le=60)


class InferenceStart(BaseModel):
    prompt: str = Field(min_length=1)
    max_new_tokens: int = Field(default=20, ge=1, le=4096)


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
