"""Unit tests for fail-fast configuration settings and serving snapshot sanitization."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config.settings import ServingConfigSnapshot, Settings


def _build_settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


@pytest.mark.unit
def test_default_settings_match_rtx3060_6gb_profile() -> None:
    settings = _build_settings()

    assert settings.model_name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert settings.model_revision == "main"
    assert settings.vllm_image == "vllm/vllm-openai:v0.7.3"
    assert settings.vllm_dtype == "bfloat16"
    assert settings.vllm_quantization is None
    assert settings.vllm_max_model_len == 4096
    assert settings.vllm_gpu_memory_utilization == pytest.approx(0.85)
    assert settings.vllm_max_num_seqs == 16
    assert settings.vllm_enforce_eager is False
    assert settings.gateway_port == 8080
    assert settings.vllm_base_url == "http://vllm:8000"
    assert settings.gpu_device_name is None
    assert settings.max_prompt_chars == 8192
    assert settings.default_max_tokens == 256
    assert settings.max_generation_tokens == 1024


@pytest.mark.unit
def test_blank_optional_env_strings_normalize_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_REVISION", "   ")
    monkeypatch.setenv("VLLM_QUANTIZATION", "")
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setenv("GPU_DEVICE_NAME", "  ")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("VLLM_BASE_URL", "http://vllm:8000/")

    settings = _build_settings()

    assert settings.model_revision is None
    assert settings.vllm_quantization is None
    assert settings.hf_token is None
    assert settings.gpu_device_name is None
    assert settings.log_level == "DEBUG"
    assert settings.vllm_base_url == "http://vllm:8000"


@pytest.mark.unit
def test_serving_config_snapshot_excludes_hf_token() -> None:
    secret_value = "hf_super_secret_token_12345"
    settings = _build_settings(
        hf_token=secret_value,
        vllm_quantization="awq_marlin",
        gpu_device_name="NVIDIA GeForce RTX 3060 Laptop GPU",
    )

    snapshot = settings.to_serving_config_snapshot()
    dumped = snapshot.model_dump()

    assert isinstance(snapshot, ServingConfigSnapshot)
    assert dumped == {
        "engine": "vllm",
        "dtype": "bfloat16",
        "quantization": "awq_marlin",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.85,
        "max_num_seqs": 16,
        "max_prompt_chars": 8192,
        "max_generation_tokens": 1024,
        "upstream_timeout_seconds": 60.0,
    }
    assert secret_value not in snapshot.model_dump_json()
    assert secret_value not in repr(settings)


@pytest.mark.unit
@pytest.mark.parametrize(
    "overrides",
    [
        {"model_name": "   "},
        {"vllm_max_model_len": 128},
        {"vllm_gpu_memory_utilization": 0.1},
        {"vllm_gpu_memory_utilization": 0.99},
        {"vllm_max_num_seqs": 0},
        {"gateway_port": 0},
        {"gateway_port": 70000},
        {"vllm_base_url": "ftp://vllm:8000"},
        {"vllm_base_url": "not-a-url"},
        {"upstream_connect_timeout_seconds": 0.0},
        {"upstream_request_timeout_seconds": -5.0},
        {"readiness_timeout_seconds": 0.0},
        {"default_max_tokens": 2048, "max_generation_tokens": 1024},
        {"max_generation_tokens": 8192, "vllm_max_model_len": 4096},
        {
            "upstream_connect_timeout_seconds": 30.0,
            "upstream_request_timeout_seconds": 10.0,
        },
        {"log_level": "VERBOSE"},
    ],
)
def test_invalid_settings_fail_fast(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _build_settings(**overrides)


@pytest.mark.unit
def test_env_example_keys_match_settings_and_contain_no_secrets() -> None:
    env_example = Path(".env.example")
    assert env_example.exists()

    keys: set[str] = set()
    for raw_line in env_example.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        keys.add(key.strip().lower())
        if key.strip() == "HF_TOKEN":
            assert value.strip() == ""

    expected_keys = set(Settings.model_fields.keys())
    assert keys == expected_keys
