"""Pydantic v2 models and YAML loader for reproducible benchmark configurations and artifacts."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.gateway.schemas import ModelProfileResponse

WorkloadMode = Literal["closed_loop"]
MetadataSource = Literal["auto_local", "api_and_local", "config_override", "partial"]
RequestPhase = Literal["warmup", "steady_state"]


class HardwareMetadata(BaseModel):
    """Hardware profile recorded in ExperimentMetadata or supplied via hardware_override."""

    model_config = ConfigDict(frozen=True)

    gpu_name: str | None = None
    gpu_vram_mib: int | None = Field(default=None, ge=0)
    gpu_driver_version: str | None = None
    cpu_model: str | None = None
    cpu_cores: int | None = Field(default=None, ge=1)
    system_ram_gb: float | None = Field(default=None, gt=0.0)
    os_info: str = Field(min_length=1)
    metadata_source: MetadataSource


class BenchmarkConfig(BaseModel):
    """Version-controlled closed-loop benchmark scenario configuration (YAML)."""

    model_config = ConfigDict(extra="forbid")

    scenario_name: str = Field(min_length=1)
    target_base_url: str = Field(min_length=1)
    workload_mode: WorkloadMode = "closed_loop"
    concurrency: int = Field(ge=1)
    warmup_requests: int = Field(default=4, ge=0)
    total_requests: int = Field(ge=1)
    stream: bool = True
    prompts: list[str] = Field(min_length=1)
    generation_params: dict[str, Any] = Field(default_factory=dict)
    request_timeout_seconds: float = Field(default=60.0, gt=0.0)
    hardware_override: HardwareMetadata | None = None
    output_dir: str = Field(default="benchmarks/results", min_length=1)

    @field_validator("scenario_name", "output_dir")
    @classmethod
    def _strip_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("value must not be blank")
        return stripped

    @field_validator("target_base_url")
    @classmethod
    def _validate_target_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("target_base_url must be a valid http:// or https:// URL")
        return cleaned

    @field_validator("prompts")
    @classmethod
    def _validate_prompts_non_empty(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for idx, prompt in enumerate(value):
            if not isinstance(prompt, str) or prompt.strip() == "":
                raise ValueError(f"prompts[{idx}] must be a non-empty string")
            cleaned.append(prompt)
        return cleaned

    @field_validator("generation_params")
    @classmethod
    def _validate_generation_params(cls, value: dict[str, Any]) -> dict[str, Any]:
        allowed = {"max_tokens", "temperature", "top_p", "stop"}
        unknown = set(value.keys()) - allowed
        if unknown:
            raise ValueError(f"Unsupported generation_params keys: {sorted(unknown)}")
        if "max_tokens" in value:
            mt = value["max_tokens"]
            if isinstance(mt, bool) or not isinstance(mt, int) or mt < 1:
                raise ValueError("generation_params.max_tokens must be an integer >= 1")
        if "temperature" in value:
            temp = value["temperature"]
            if (
                isinstance(temp, bool)
                or not isinstance(temp, int | float)
                or not 0.0 <= temp <= 2.0
            ):
                raise ValueError("generation_params.temperature must be between 0.0 and 2.0")
        if "top_p" in value:
            tp = value["top_p"]
            if isinstance(tp, bool) or not isinstance(tp, int | float) or not 0.0 < tp <= 1.0:
                raise ValueError("generation_params.top_p must be in (0.0, 1.0]")
        return value


class ExperimentMetadata(BaseModel):
    """Complete execution context captured for benchmark reproducibility."""

    model_config = ConfigDict(frozen=True)

    run_id: str = Field(min_length=1)
    started_at_utc: datetime
    completed_at_utc: datetime
    git_commit: str | None = None
    model_profile: ModelProfileResponse
    hardware: HardwareMetadata
    benchmark_config: BenchmarkConfig
    model_load_time_seconds: float | None = Field(default=None, ge=0.0)
    warmup_duration_seconds: float = Field(ge=0.0)
    steady_state_wall_seconds: float = Field(ge=0.0)


class RawRequestRecord(BaseModel):
    """Raw timing, token, and status telemetry for a single benchmark request."""

    model_config = ConfigDict(frozen=True)

    request_index: int = Field(ge=0)
    phase: RequestPhase
    request_id: str | None = None
    prompt_chars: int = Field(ge=1)
    dispatch_monotonic_s: float
    first_token_monotonic_s: float | None = None
    end_monotonic_s: float
    success: bool
    timed_out: bool
    http_status: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    e2e_latency_ms: float | None = Field(default=None, ge=0.0)
    itl_ms: float | None = Field(default=None, ge=0.0)


class LatencyDistribution(BaseModel):
    """Summary statistics and R-7 linear-interpolated percentiles in milliseconds."""

    model_config = ConfigDict(frozen=True)

    count: int = Field(ge=0)
    mean_ms: float | None = None
    min_ms: float | None = None
    max_ms: float | None = None
    p50_ms: float | None = None
    p90_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None


class BenchmarkSummary(BaseModel):
    """Aggregated steady-state metrics implementing all 9 specification formulas."""

    model_config = ConfigDict(frozen=True)

    total_requests: int = Field(ge=0)
    successful_requests: int = Field(ge=0)
    failed_requests: int = Field(ge=0)
    timeout_requests: int = Field(ge=0)
    error_breakdown: dict[str, int]
    steady_state_wall_seconds: float = Field(ge=0.0)
    ttft: LatencyDistribution
    e2e_latency: LatencyDistribution
    itl: LatencyDistribution
    output_tokens_per_second: float | None = None
    mean_per_request_output_tps: float | None = None
    mean_per_request_decode_tps: float | None = None
    aggregate_throughput_tokens_per_second: float | None = None
    successful_rps: float | None = None
    attempted_rps: float | None = None
    error_rate_percent: float = Field(ge=0.0, le=100.0)
    timeout_rate_percent: float = Field(ge=0.0, le=100.0)


class BenchmarkArtifact(BaseModel):
    """Top-level JSON output written by the benchmark runner."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = Field(default="1.0.0")
    metadata: ExperimentMetadata
    summary: BenchmarkSummary
    raw_records: list[RawRequestRecord]


class BenchmarkRunRow(BaseModel):
    """Flattened comparison row representing a single benchmark run."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    scenario_name: str
    model_id: str
    gpu_name: str | None
    gpu_vram_mib: int | None
    dtype: str
    max_model_len: int
    gpu_memory_utilization: float
    stream: bool
    workload_mode: WorkloadMode
    concurrency: int
    warmup_requests: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    timeout_requests: int
    model_load_time_s: float | None
    warmup_duration_s: float
    steady_state_wall_s: float
    ttft_p50_ms: float | None
    ttft_p90_ms: float | None
    ttft_p95_ms: float | None
    ttft_p99_ms: float | None
    e2e_p50_ms: float | None
    e2e_p90_ms: float | None
    e2e_p95_ms: float | None
    e2e_p99_ms: float | None
    itl_p50_ms: float | None
    itl_p95_ms: float | None
    output_tps: float | None
    aggregate_tps: float | None
    successful_rps: float | None
    attempted_rps: float | None
    error_rate_pct: float
    timeout_rate_pct: float


class ComparisonReport(BaseModel):
    """Structured multi-run comparison exported as Markdown and CSV."""

    model_config = ConfigDict(frozen=True)

    report_name: str = Field(min_length=1)
    generated_at_utc: datetime
    runs: list[BenchmarkRunRow] = Field(min_length=1)
    mismatch_warnings: list[str]
    methodology_notes: str = Field(min_length=1)
    limitations: list[str] = Field(min_length=1)


def load_benchmark_config(config_path: str | Path) -> BenchmarkConfig:
    """Load and validate a versioned YAML benchmark configuration fail-fast."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Benchmark config file not found: {path}")
    raw_data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Benchmark config must be a YAML mapping: {path}")
    return BenchmarkConfig.model_validate(raw_data)
