"""Unit tests for vLLM GPU-only CLI argument builder and hardware compatibility validator."""

from __future__ import annotations

import pytest

from src.config.settings import Settings
from src.inference.vllm_args import (
    GpuCompatibilityError,
    build_vllm_serve_args,
    validate_gpu_compatibility,
)


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


@pytest.mark.unit
def test_build_vllm_serve_args_default_rtx3060_bf16() -> None:
    settings = _settings()
    args = build_vllm_serve_args(settings)

    assert args == [
        "--model",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.85",
        "--max-num-seqs",
        "16",
        "--revision",
        "main",
    ]
    assert "--quantization" not in args
    assert "--enforce-eager" not in args


@pytest.mark.unit
def test_build_vllm_serve_args_awq_contingency_and_enforce_eager() -> None:
    settings = _settings(
        model_name="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
        model_revision=None,
        vllm_dtype="float16",
        vllm_quantization="awq_marlin",
        vllm_gpu_memory_utilization=0.75,
        vllm_enforce_eager=True,
    )
    args = build_vllm_serve_args(settings)

    assert "--revision" not in args
    assert "--quantization" in args
    assert args[args.index("--quantization") + 1] == "awq_marlin"
    assert "--enforce-eager" in args
    assert args[args.index("--gpu-memory-utilization") + 1] == "0.75"


@pytest.mark.unit
@pytest.mark.parametrize("bad_quant", ["cpu", "GGUF"])
def test_build_vllm_serve_args_rejects_cpu_quantizations(bad_quant: str) -> None:
    settings = _settings(vllm_quantization=bad_quant)
    with pytest.raises(GpuCompatibilityError):
        build_vllm_serve_args(settings)


@pytest.mark.unit
def test_validate_gpu_compatibility_passes_for_rtx3060_laptop_6gb() -> None:
    settings = _settings()
    report = validate_gpu_compatibility(compute_capability=8.6, vram_mib=6144, settings=settings)

    assert report.compatible is True
    assert report.errors == []
    assert report.warnings == []


@pytest.mark.unit
def test_validate_gpu_compatibility_rejects_missing_gpu_no_cpu_fallback() -> None:
    settings = _settings()
    report = validate_gpu_compatibility(compute_capability=None, vram_mib=None, settings=settings)

    assert report.compatible is False
    assert any("CPU fallback is disabled" in err for err in report.errors)


@pytest.mark.unit
def test_validate_gpu_compatibility_rejects_quadro_p2000_pascal_sm61() -> None:
    settings = _settings()
    report = validate_gpu_compatibility(compute_capability=6.1, vram_mib=5120, settings=settings)

    assert report.compatible is False
    assert any("7.5" in err for err in report.errors)
    assert any("6144" in err for err in report.errors)


@pytest.mark.unit
def test_validate_gpu_compatibility_rejects_fp8_on_ampere_sm86() -> None:
    settings = _settings(vllm_quantization="fp8")
    report = validate_gpu_compatibility(compute_capability=8.6, vram_mib=6144, settings=settings)

    assert report.compatible is False
    assert any("8.9" in err for err in report.errors)


@pytest.mark.unit
def test_validate_gpu_compatibility_rejects_bf16_on_turing_sm75() -> None:
    settings = _settings(vllm_dtype="bfloat16")
    report = validate_gpu_compatibility(compute_capability=7.5, vram_mib=16384, settings=settings)

    assert report.compatible is False
    assert any("float16" in err for err in report.errors)


@pytest.mark.unit
def test_validate_gpu_compatibility_warns_on_aggressive_6gb_settings() -> None:
    settings = _settings(vllm_max_model_len=8192, vllm_gpu_memory_utilization=0.92)
    report = validate_gpu_compatibility(compute_capability=8.6, vram_mib=6144, settings=settings)

    assert report.compatible is True
    assert len(report.warnings) == 2
