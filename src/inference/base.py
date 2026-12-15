"""Inference client protocol, normalized domain DTOs, and typed exceptions."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from src.config.settings import ServingConfigSnapshot

FinishReason = Literal["stop", "length", "unknown"]
UpstreamStatus = Literal["healthy", "loading", "unavailable", "timeout"]
ModelStatus = Literal["loading", "ready", "unavailable"]


class InferenceError(Exception):
    """Base domain exception for upstream inference failures."""

    def __init__(self, message: str, *, error_code: str) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code


class ModelNotReadyError(InferenceError):
    """Raised when the inference server or target model is not ready yet (HTTP 503)."""

    def __init__(
        self,
        message: str = "Inference server is not ready to serve generation requests.",
    ) -> None:
        super().__init__(message, error_code="MODEL_NOT_READY")


class UpstreamUnavailableError(InferenceError):
    """Raised when the inference backend cannot be reached (HTTP 502)."""

    def __init__(self, message: str = "Inference backend is currently unavailable.") -> None:
        super().__init__(message, error_code="UPSTREAM_UNAVAILABLE")


class UpstreamTimeoutError(InferenceError):
    """Raised when an upstream inference request exceeds its timeout (HTTP 504)."""

    def __init__(
        self,
        message: str = "Inference backend timed out while processing the request.",
    ) -> None:
        super().__init__(message, error_code="UPSTREAM_TIMEOUT")


class UpstreamProtocolError(InferenceError):
    """Raised when upstream returns an unexpected HTTP status or malformed payload (HTTP 502)."""

    def __init__(
        self,
        message: str = "Inference backend returned an unexpected response.",
    ) -> None:
        super().__init__(message, error_code="UPSTREAM_ERROR")


class InferenceTokenUsage(BaseModel):
    """Normalized token usage counts; explicit None when backend omits counts."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class InferenceGenerationParams(BaseModel):
    """Validated generation inputs passed from gateway routes to the inference adapter."""

    model_config = ConfigDict(frozen=True)

    prompt: str = Field(min_length=1)
    max_tokens: int = Field(ge=1)
    temperature: float = Field(ge=0.0, le=2.0)
    top_p: float = Field(gt=0.0, le=1.0)
    stop: list[str] | None = None


class InferenceGenerationResult(BaseModel):
    """Normalized synchronous generation output from the inference backend."""

    model_config = ConfigDict(frozen=True)

    model: str = Field(min_length=1)
    generated_text: str
    finish_reason: FinishReason
    usage: InferenceTokenUsage
    latency_ms: float = Field(ge=0.0)


class InferenceStreamChunk(BaseModel):
    """Normalized incremental streaming unit emitted by the inference backend."""

    model_config = ConfigDict(frozen=True)

    delta: str = ""
    model: str | None = None
    finish_reason: FinishReason | None = None
    usage: InferenceTokenUsage | None = None


class InferenceStream(Protocol):
    """Open upstream inference stream that guarantees socket closure on aclose()."""

    def __aiter__(self) -> AsyncIterator[InferenceStreamChunk]:
        """Yield incremental chunks until upstream completion."""
        ...

    async def aclose(self) -> None:
        """Close the upstream stream immediately to cancel GPU generation."""
        ...


class UpstreamHealthState(BaseModel):
    """Point-in-time upstream readiness evaluation."""

    model_config = ConfigDict(frozen=True)

    ready: bool
    model_id: str = Field(min_length=1)
    upstream_status: UpstreamStatus
    reason: str | None = None


class ModelProfileData(BaseModel):
    """Model profile and non-sensitive serving snapshot returned by GET /model."""

    model_config = ConfigDict(frozen=True)

    model_id: str = Field(min_length=1)
    model_revision: str | None = None
    status: ModelStatus
    model_load_time_seconds: float | None = Field(default=None, ge=0.0)
    gpu_device: str | None = None
    serving_config: ServingConfigSnapshot


class InferenceClient(Protocol):
    """Backend-agnostic protocol decoupling business logic from vLLM specifics."""

    async def check_readiness(self) -> UpstreamHealthState:
        """Probe upstream server health and verify configured model registration."""
        ...

    async def get_model_profile(self) -> ModelProfileData:
        """Return live model status, cold-start load time, and serving configuration."""
        ...

    async def generate(
        self,
        params: InferenceGenerationParams,
        request_id: str,
    ) -> InferenceGenerationResult:
        """Execute a single synchronous text generation request."""
        ...

    async def open_stream(
        self,
        params: InferenceGenerationParams,
        request_id: str,
    ) -> InferenceStream:
        """Open a streaming generation request; raises pre-stream errors before returning."""
        ...

    async def aclose(self) -> None:
        """Release underlying HTTP connection pool resources."""
        ...
