"""Pydantic v2 request, response, SSE event, health, and error schemas for the API Gateway."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config.settings import ServingConfigSnapshot, Settings
from src.inference.base import FinishReason, ModelStatus, UpstreamStatus

ErrorCode = Literal[
    "VALIDATION_ERROR",
    "MODEL_NOT_READY",
    "UPSTREAM_UNAVAILABLE",
    "UPSTREAM_TIMEOUT",
    "UPSTREAM_ERROR",
    "STREAM_INTERRUPTED",
    "INTERNAL_ERROR",
]


class FieldValidationError(BaseModel):
    """Safe per-field validation detail returned inside ErrorResponse.details."""

    model_config = ConfigDict(frozen=True)

    field: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class RuntimeValidationError(Exception):
    """Raised when request fields violate dynamic runtime bounds from Settings."""

    def __init__(self, details: list[FieldValidationError]) -> None:
        super().__init__("Request failed runtime guardrail validation.")
        self.details = details


class ErrorResponse(BaseModel):
    """Unified sanitized error envelope for HTTP 4xx/5xx and SSE event: error frames."""

    model_config = ConfigDict(frozen=True)

    error_code: ErrorCode
    message: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    details: list[FieldValidationError] | None = None


class GenerateRequest(BaseModel):
    """Incoming payload for synchronous and streaming text generation endpoints."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    stop: list[str] | None = Field(default=None, min_length=1, max_length=4)

    @field_validator("prompt")
    @classmethod
    def _validate_prompt_non_blank(cls, value: str) -> str:
        if value.strip() == "":
            raise ValueError("prompt must not be empty or whitespace only")
        return value

    @field_validator("stop")
    @classmethod
    def _validate_stop_sequences(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        for seq in value:
            if len(seq) == 0:
                raise ValueError("stop sequences must not be empty")
            if len(seq) > 64:
                raise ValueError("each stop sequence must be at most 64 characters")
        return value

    def validate_runtime_bounds(self, settings: Settings) -> tuple[int, list[FieldValidationError]]:
        """Validate prompt length and max_tokens against dynamic Settings bounds."""
        errors: list[FieldValidationError] = []
        if len(self.prompt) > settings.max_prompt_chars:
            errors.append(
                FieldValidationError(
                    field="prompt",
                    reason=f"prompt length must be at most {settings.max_prompt_chars} characters",
                )
            )

        resolved_max_tokens = (
            self.max_tokens if self.max_tokens is not None else settings.default_max_tokens
        )
        if resolved_max_tokens > settings.max_generation_tokens:
            errors.append(
                FieldValidationError(
                    field="max_tokens",
                    reason=f"max_tokens must be at most {settings.max_generation_tokens}",
                )
            )
        return resolved_max_tokens, errors


class TokenUsage(BaseModel):
    """Token usage statistics returned by inference endpoints (null when unavailable)."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class GenerateResponse(BaseModel):
    """Synchronous generation response payload for POST /v1/generate."""

    model_config = ConfigDict(frozen=True)

    request_id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    generated_text: str
    finish_reason: FinishReason
    usage: TokenUsage
    latency_ms: float = Field(ge=0.0)


class SSETokenEvent(BaseModel):
    """Payload for SSE `event: token` incremental text fragments."""

    model_config = ConfigDict(frozen=True)

    request_id: str = Field(min_length=1)
    index: int = Field(ge=0)
    delta: str


class SSEDoneEvent(BaseModel):
    """Payload for SSE `event: done` stream completion signal."""

    model_config = ConfigDict(frozen=True)

    request_id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    finish_reason: FinishReason
    usage: TokenUsage
    latency_ms: float = Field(ge=0.0)


class ModelProfileResponse(BaseModel):
    """Response payload for GET /model."""

    model_config = ConfigDict(frozen=True)

    model_id: str = Field(min_length=1)
    model_revision: str | None = None
    status: ModelStatus
    model_load_time_seconds: float | None = Field(default=None, ge=0.0)
    gpu_device: str | None = None
    serving_config: ServingConfigSnapshot


class HealthResponse(BaseModel):
    """Response payload for GET /health (gateway liveness only)."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok"] = "ok"
    service: str = Field(default="openllm-api-gateway", min_length=1)
    timestamp: datetime


class ReadinessResponse(BaseModel):
    """Response payload for GET /ready (upstream inference & model readiness)."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ready", "not_ready"]
    model_id: str = Field(min_length=1)
    upstream_status: UpstreamStatus
    reason: str | None = None
    timestamp: datetime
