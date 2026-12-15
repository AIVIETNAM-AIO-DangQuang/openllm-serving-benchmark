"""Unit tests for API Gateway Pydantic v2 schemas and runtime guardrail bounds."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from src.config.settings import Settings
from src.gateway.schemas import (
    ErrorResponse,
    FieldValidationError,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    ModelProfileResponse,
    ReadinessResponse,
    SSEDoneEvent,
    SSETokenEvent,
    TokenUsage,
)


@pytest.mark.unit
def test_generate_request_defaults_and_valid_runtime_bounds(test_settings: Settings) -> None:
    req = GenerateRequest(prompt="Explain continuous batching.")

    assert req.max_tokens is None
    assert req.temperature == pytest.approx(0.7)
    assert req.top_p == pytest.approx(0.9)
    assert req.stop is None

    resolved_max_tokens, errors = req.validate_runtime_bounds(test_settings)
    assert resolved_max_tokens == test_settings.default_max_tokens
    assert errors == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": ""},
        {"prompt": "   \t\n  "},
        {"prompt": "hello", "max_tokens": 0},
        {"prompt": "hello", "max_tokens": -10},
        {"prompt": "hello", "temperature": -0.01},
        {"prompt": "hello", "temperature": 2.01},
        {"prompt": "hello", "top_p": 0.0},
        {"prompt": "hello", "top_p": 1.01},
        {"prompt": "hello", "stop": []},
        {"prompt": "hello", "stop": ["a", "b", "c", "d", "e"]},
        {"prompt": "hello", "stop": [""]},
        {"prompt": "hello", "stop": ["x" * 65]},
        {"prompt": "hello", "max_token": 64},
    ],
)
def test_generate_request_rejects_invalid_values_and_extra_fields(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        GenerateRequest.model_validate(payload)


@pytest.mark.unit
def test_generate_request_runtime_bounds_reject_oversized_prompt_and_max_tokens(
    test_settings: Settings,
) -> None:
    req = GenerateRequest(
        prompt="a" * (test_settings.max_prompt_chars + 1),
        max_tokens=test_settings.max_generation_tokens + 1,
    )
    _, errors = req.validate_runtime_bounds(test_settings)

    assert len(errors) == 2
    assert {err.field for err in errors} == {"prompt", "max_tokens"}


@pytest.mark.unit
def test_sse_error_health_and_model_response_schemas(test_settings: Settings) -> None:
    usage = TokenUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
    resp = GenerateResponse(
        request_id="req-1",
        model=test_settings.model_name,
        generated_text="ok",
        finish_reason="stop",
        usage=usage,
        latency_ms=12.5,
    )
    assert resp.usage.total_tokens == 30

    token_evt = SSETokenEvent(request_id="req-1", index=0, delta="Hi")
    done_evt = SSEDoneEvent(
        request_id="req-1",
        model=test_settings.model_name,
        finish_reason="length",
        usage=TokenUsage(),
        latency_ms=40.0,
    )
    assert token_evt.index == 0
    assert done_evt.usage.completion_tokens is None

    err = ErrorResponse(
        error_code="VALIDATION_ERROR",
        message="Invalid input",
        request_id="req-1",
        details=[FieldValidationError(field="prompt", reason="blank")],
    )
    assert err.details is not None
    assert err.details[0].field == "prompt"

    now = datetime.now(UTC)
    health = HealthResponse(timestamp=now)
    readiness = ReadinessResponse(
        status="not_ready",
        model_id=test_settings.model_name,
        upstream_status="loading",
        reason="Loading weights",
        timestamp=now,
    )
    profile = ModelProfileResponse(
        model_id=test_settings.model_name,
        model_revision="main",
        status="ready",
        model_load_time_seconds=12.3,
        gpu_device=test_settings.gpu_device_name,
        serving_config=test_settings.to_serving_config_snapshot(),
    )
    assert health.status == "ok"
    assert readiness.status == "not_ready"
    assert profile.serving_config.engine == "vllm"
