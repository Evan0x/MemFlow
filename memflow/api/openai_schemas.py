"""Strict, deliberately small OpenAI-compatible request surface."""

from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    model: str = Field(min_length=1)
    prompt: str = Field(min_length=1, max_length=100_000)
    max_tokens: int = Field(default=20, ge=1, le=4096)
    temperature: float = Field(default=1.0, gt=0, le=5)
    top_p: float = Field(default=1.0, gt=0, le=1)
    stop: Optional[Union[str, list[str]]] = None
    seed: Optional[int] = Field(default=None, ge=0, le=9223372036854775807)
    stream: bool = False
    stream_options: Optional[dict[Literal["include_usage"], bool]] = None

    @field_validator("prompt")
    @classmethod
    def nonblank_prompt(cls, value):
        if not value.strip():
            raise ValueError("prompt must contain non-whitespace text")
        return value

    @field_validator("stop")
    @classmethod
    def valid_stop(cls, value):
        if value is None:
            return value
        items = [value] if isinstance(value, str) else value
        if not 1 <= len(items) <= 4 or any(not item or len(item) > 256 for item in items):
            raise ValueError("stop must contain 1 to 4 non-empty strings of at most 256 characters")
        return value
