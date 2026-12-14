"""Cấu hình ứng dụng và các mô hình snapshot phục vụ không chứa dữ liệu nhạy cảm."""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
VllmDtype = Literal["bfloat16", "float16", "auto"]


def _empty_str_to_none(value: object) -> object:
    if isinstance(value, str) and value.strip() == "":
        return None
    return value


class ServingConfigSnapshot(BaseModel):
    """Cấu hình phục vụ không nhạy cảm được hiển thị thông qua GET /model và siêu dữ liệu kiểm chuẩn (benchmark metadata)."""

    model_config = ConfigDict(frozen=True)

    engine: str = Field(default="vllm", min_length=1)
    dtype: str = Field(min_length=1)
    quantization: str | None = None
    max_model_len: int = Field(ge=256)
    gpu_memory_utilization: float = Field(gt=0.1, le=0.98)
    max_num_seqs: int = Field(ge=1)
    max_prompt_chars: int = Field(ge=1)
    max_generation_tokens: int = Field(ge=1)
    upstream_timeout_seconds: float = Field(gt=0.0)


class Settings(BaseSettings):
    """Fail-fast typed settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Model & vLLM configuration (defaults validated for RTX 3060 Laptop GPU, 6 GB, SM 8.6)
    model_name: str = Field(default="Qwen/Qwen2.5-1.5B-Instruct", min_length=1)
    model_revision: str | None = Field(default="main")
    vllm_image: str = Field(default="vllm/vllm-openai:v0.7.3", min_length=1)
    vllm_dtype: VllmDtype = Field(default="bfloat16")
    vllm_quantization: str | None = Field(default=None)
    vllm_max_model_len: int = Field(default=4096, ge=256)
    vllm_gpu_memory_utilization: float = Field(default=0.85, gt=0.1, le=0.98)
    vllm_max_num_seqs: int = Field(default=16, ge=1, le=256)
    vllm_enforce_eager: bool = Field(default=False)

    # Optional secret for gated HuggingFace models (never exposed in snapshots or logs)
    hf_token: SecretStr | None = Field(default=None)

    # Gateway service settings
    gateway_host: str = Field(default="0.0.0.0", min_length=1)
    gateway_port: int = Field(default=8080, ge=1, le=65535)
    vllm_base_url: str = Field(default="http://vllm:8000")
    gpu_device_name: str | None = Field(default=None)
    upstream_connect_timeout_seconds: float = Field(default=5.0, gt=0.0)
    upstream_request_timeout_seconds: float = Field(default=60.0, gt=0.0)
    readiness_timeout_seconds: float = Field(default=3.0, gt=0.0)
    log_level: LogLevel = Field(default="INFO")

    # Input & generation guardrails
    max_prompt_chars: int = Field(default=8192, ge=1)
    default_max_tokens: int = Field(default=256, ge=1)
    max_generation_tokens: int = Field(default=1024, ge=1)

    @field_validator(
        "model_revision",
        "vllm_quantization",
        "hf_token",
        "gpu_device_name",
        mode="before",
    )
    @classmethod
    def _normalize_optional_blank(cls, value: object) -> object:
        return _empty_str_to_none(value)

    @field_validator("model_name", "vllm_image", "gateway_host")
    @classmethod
    def _strip_required_strings(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("value must not be blank")
        return stripped

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("vllm_base_url")
    @classmethod
    def _validate_vllm_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("vllm_base_url must be a valid http:// or https:// URL")
        return cleaned

    @model_validator(mode="after")
    def _validate_cross_field_bounds(self) -> Settings:
        if self.default_max_tokens > self.max_generation_tokens:
            raise ValueError(
                "default_max_tokens must be less than or equal to max_generation_tokens"
            )
        if self.max_generation_tokens > self.vllm_max_model_len:
            raise ValueError(
                "max_generation_tokens must be less than or equal to vllm_max_model_len"
            )
        if self.upstream_connect_timeout_seconds > self.upstream_request_timeout_seconds:
            raise ValueError(
                "upstream_connect_timeout_seconds must be less than or equal to "
                "upstream_request_timeout_seconds"
            )
        return self

    def to_serving_config_snapshot(self) -> ServingConfigSnapshot:
        """Build a sanitized serving snapshot excluding all secret fields."""
        return ServingConfigSnapshot(
            engine="vllm",
            dtype=self.vllm_dtype,
            quantization=self.vllm_quantization,
            max_model_len=self.vllm_max_model_len,
            gpu_memory_utilization=self.vllm_gpu_memory_utilization,
            max_num_seqs=self.vllm_max_num_seqs,
            max_prompt_chars=self.max_prompt_chars,
            max_generation_tokens=self.max_generation_tokens,
            upstream_timeout_seconds=self.upstream_request_timeout_seconds,
        )


def load_settings() -> Settings:
    """Load and validate application settings fail-fast."""
    return Settings()
