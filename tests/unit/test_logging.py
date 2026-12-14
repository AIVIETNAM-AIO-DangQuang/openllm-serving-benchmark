"""Unit tests for structured JSON logging, context binding, and secret redaction."""

from __future__ import annotations

import json
from io import StringIO

import pytest
from pydantic import SecretStr

from src.monitoring.logging import (
    REDACTED_VALUE,
    bind_request_context,
    clear_request_context,
    get_logger,
)


@pytest.mark.unit
def test_structured_json_log_includes_context_and_preserves_token_counts(
    log_stream: StringIO,
) -> None:
    bind_request_context(request_id="req-12345")
    logger = get_logger("openllm.gateway")
    logger.info(
        "generation_completed",
        prompt_tokens=24,
        completion_tokens=64,
        total_tokens=88,
        latency_ms=312.5,
    )

    lines = [line for line in log_stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1

    payload = json.loads(lines[0])
    assert payload["event"] == "generation_completed"
    assert payload["level"] == "info"
    assert payload["logger"] == "openllm.gateway"
    assert payload["request_id"] == "req-12345"
    assert payload["prompt_tokens"] == 24
    assert payload["completion_tokens"] == 64
    assert payload["total_tokens"] == 88
    assert payload["latency_ms"] == pytest.approx(312.5)
    assert "timestamp" in payload


@pytest.mark.unit
def test_sensitive_keys_and_secret_str_are_redacted(log_stream: StringIO) -> None:
    logger = get_logger("openllm.config")
    logger.warning(
        "upstream_auth_debug",
        hf_token="hf_live_secret_xyz",
        api_key="sk-secret-999",
        nested={"authorization": "Bearer abc", "safe_field": "ok"},
        wrapped=SecretStr("top-secret-value"),
    )

    raw_output = log_stream.getvalue()
    assert "hf_live_secret_xyz" not in raw_output
    assert "sk-secret-999" not in raw_output
    assert "Bearer abc" not in raw_output
    assert "top-secret-value" not in raw_output

    payload = json.loads(raw_output.strip())
    assert payload["hf_token"] == REDACTED_VALUE
    assert payload["api_key"] == REDACTED_VALUE
    assert payload["nested"]["authorization"] == REDACTED_VALUE
    assert payload["nested"]["safe_field"] == "ok"
    assert payload["wrapped"] == REDACTED_VALUE


@pytest.mark.unit
def test_clear_request_context_removes_bound_request_id(log_stream: StringIO) -> None:
    bind_request_context(request_id="req-temp")
    clear_request_context()
    logger = get_logger("openllm.health")
    logger.info("health_checked")

    payload = json.loads(log_stream.getvalue().strip())
    assert "request_id" not in payload
