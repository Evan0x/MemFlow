"""Validated, dependency-free environment configuration for the HTTP API."""

from dataclasses import dataclass
import os
from urllib.parse import urlsplit


def _int(name, default, minimum=1, maximum=None):
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be between {minimum} and {maximum or 'unbounded'}")
    return value


def _float(name, default, minimum=0.01, maximum=None):
    try:
        value = float(os.environ.get(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be between {minimum} and {maximum or 'unbounded'}")
    return value


@dataclass(frozen=True)
class ApiSettings:
    public_demo: bool
    cookie_secure: bool
    cors_origins: tuple[str, ...]
    rate_limit_requests: int
    rate_limit_window_seconds: float
    max_prompt_chars: int
    max_prompt_tokens: int
    max_generated_tokens: int
    max_batch_size: int
    max_concurrent_requests: int
    queue_capacity: int
    request_timeout_seconds: float
    approved_model_ids: tuple[str, ...]

    @classmethod
    def from_env(cls):
        demo = os.environ.get("PUBLIC_DEMO_MODE", "false").strip().lower() in {"1", "true", "yes", "on"}
        split = lambda name, default="": tuple(x.strip() for x in os.environ.get(name, default).split(",") if x.strip())
        origins = split("MEMFLOW_CORS_ORIGINS")
        for origin in origins:
            parts = urlsplit(origin)
            if (origin == "*" or parts.scheme not in {"http", "https"} or not parts.netloc or
                    parts.path or parts.query or parts.fragment or parts.username or parts.password):
                raise ValueError("MEMFLOW_CORS_ORIGINS must contain exact http(s) origins without paths or wildcards")
        secure_value = os.environ.get("MEMFLOW_COOKIE_SECURE", "true" if demo else "false").strip().lower()
        if secure_value not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
            raise ValueError("MEMFLOW_COOKIE_SECURE must be a boolean")
        values = dict(
            public_demo=demo,
            cookie_secure=secure_value in {"1", "true", "yes", "on"},
            cors_origins=origins,
            rate_limit_requests=_int("MEMFLOW_RATE_LIMIT_REQUESTS", 30 if demo else 300),
            rate_limit_window_seconds=_float("MEMFLOW_RATE_LIMIT_WINDOW_SECONDS", 60),
            max_prompt_chars=_int("MEMFLOW_MAX_PROMPT_CHARS", 8000 if demo else 100000),
            max_prompt_tokens=_int("MEMFLOW_MAX_PROMPT_TOKENS", 2048 if demo else 32768),
            max_generated_tokens=_int("MEMFLOW_MAX_GENERATED_TOKENS", 128 if demo else 4096),
            max_batch_size=_int("MEMFLOW_MAX_BATCH_SIZE", 2),
            max_concurrent_requests=_int("MEMFLOW_MAX_CONCURRENT_SESSIONS", 2),
            queue_capacity=_int("MEMFLOW_MAX_QUEUE_CAPACITY", 8 if demo else 16),
            request_timeout_seconds=_float("MEMFLOW_REQUEST_TIMEOUT_SECONDS", 120 if demo else 900),
            approved_model_ids=split("MEMFLOW_APPROVED_MODEL_IDS", "gpt2,local:gpt2,local:gpt2-tiny") if demo else (),
        )
        if demo:
            ceilings = {"rate_limit_requests": 120, "max_prompt_chars": 16000,
                        "max_prompt_tokens": 4096, "max_generated_tokens": 512,
                        "max_batch_size": 4, "max_concurrent_requests": 4, "queue_capacity": 16}
            for name, ceiling in ceilings.items():
                values[name] = min(values[name], ceiling)
        return cls(**values)
