"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

from collections.abc import Generator
from io import StringIO

import pytest
import respx

from src.config.settings import Settings
from src.monitoring.logging import clear_request_context, configure_logging


@pytest.fixture
def test_settings() -> Settings:
    """Return deterministic Settings isolated from any local .env file."""
    return Settings(
        _env_file=None,
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        model_revision="main",
        vllm_image="vllm/vllm-openai:v0.7.3",
        vllm_dtype="bfloat16",
        vllm_quantization=None,
        vllm_max_model_len=4096,
        vllm_gpu_memory_utilization=0.85,
        vllm_max_num_seqs=16,
        vllm_enforce_eager=False,
        hf_token=None,
        gateway_host="127.0.0.1",
        gateway_port=8080,
        vllm_base_url="http://vllm.test:8000",
        gpu_device_name="NVIDIA GeForce RTX 3060 Laptop GPU",
        upstream_connect_timeout_seconds=2.0,
        upstream_request_timeout_seconds=10.0,
        readiness_timeout_seconds=1.0,
        log_level="DEBUG",
        max_prompt_chars=4096,
        default_max_tokens=128,
        max_generation_tokens=512,
    )


@pytest.fixture
def log_stream() -> Generator[StringIO, None, None]:
    """Capture structured JSON logs emitted during a test."""
    buffer = StringIO()
    configure_logging(log_level="DEBUG", stream=buffer)
    clear_request_context()
    try:
        yield buffer
    finally:
        clear_request_context()


@pytest.fixture
def mock_vllm_router(test_settings: Settings) -> Generator[respx.MockRouter, None, None]:
    """Provide an isolated respx mock router bound to the test vLLM base URL."""
    with respx.mock(base_url=test_settings.vllm_base_url, assert_all_called=False) as router:
        yield router
