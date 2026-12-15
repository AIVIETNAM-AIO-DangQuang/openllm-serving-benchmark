"""GPU-only vLLM CLI argument builder and hardware compatibility validator."""

from __future__ import annotations

import json
import sys
from typing import Final

from pydantic import BaseModel, ConfigDict

from src.config.settings import Settings, load_settings

MIN_VLLM_COMPUTE_CAPABILITY: Final[float] = 7.5
MIN_FP8_COMPUTE_CAPABILITY: Final[float] = 8.9
MIN_BF16_COMPUTE_CAPABILITY: Final[float] = 8.0
MIN_RECOMMENDED_VRAM_MIB: Final[int] = 6144
_UNSUPPORTED_CPU_QUANTIZATIONS: Final[frozenset[str]] = frozenset({"cpu", "gguf"})


class GpuCompatibilityError(ValueError):
    """Raised when target GPU hardware or vLLM flags violate GPU-only serving constraints."""


class GpuCompatibilityReport(BaseModel):
    """Structured compatibility verdict for a target NVIDIA GPU and serving config."""

    model_config = ConfigDict(frozen=True)

    compatible: bool
    compute_capability: float | None
    vram_mib: int | None
    errors: list[str]
    warnings: list[str]


def validate_gpu_compatibility(
    compute_capability: float | None,
    vram_mib: int | None,
    settings: Settings,
) -> GpuCompatibilityReport:
    """Validate GPU hardware against official vLLM and Qwen2.5 serving requirements.

    Enforces fail-fast GPU-only policy (no silent CPU fallback per spec FR-012).
    """
    errors: list[str] = []
    warnings: list[str] = []

    if compute_capability is None or vram_mib is None or vram_mib <= 0:
        errors.append(
            "No compatible NVIDIA GPU detected. CPU fallback is disabled in MVP; "
            "deploy on an NVIDIA GPU with Compute Capability >= 7.5."
        )
        return GpuCompatibilityReport(
            compatible=False,
            compute_capability=compute_capability,
            vram_mib=vram_mib,
            errors=errors,
            warnings=warnings,
        )

    if compute_capability < MIN_VLLM_COMPUTE_CAPABILITY:
        errors.append(
            f"GPU Compute Capability {compute_capability:.1f} is below official vLLM minimum "
            f"({MIN_VLLM_COMPUTE_CAPABILITY:.1f}, Turing or newer)."
        )

    if settings.vllm_dtype == "bfloat16" and compute_capability < MIN_BF16_COMPUTE_CAPABILITY:
        errors.append(
            "VLLM_DTYPE=bfloat16 requires Ampere or newer "
            f"(SM >= {MIN_BF16_COMPUTE_CAPABILITY:.1f}); detected SM {compute_capability:.1f}. "
            "Use VLLM_DTYPE=float16 instead."
        )

    quant = settings.vllm_quantization.lower() if settings.vllm_quantization else None
    if quant is not None and "fp8" in quant and compute_capability < MIN_FP8_COMPUTE_CAPABILITY:
        errors.append(
            "FP8 quantization requires Ada Lovelace/Hopper "
            f"(SM >= {MIN_FP8_COMPUTE_CAPABILITY:.1f}); detected SM {compute_capability:.1f}."
        )

    if vram_mib < MIN_RECOMMENDED_VRAM_MIB:
        errors.append(
            f"Detected VRAM ({vram_mib} MiB) is below minimum "
            f"{MIN_RECOMMENDED_VRAM_MIB} MiB (6 GB) required for stable concurrent vLLM serving."
        )
    elif vram_mib <= 6144:
        if settings.vllm_max_model_len > 4096:
            warnings.append(
                f"VLLM_MAX_MODEL_LEN={settings.vllm_max_model_len} may risk KV-cache OOM on a "
                "6 GB GPU; keep <= 4096 or switch to AWQ INT4 quantization."
            )
        if settings.vllm_gpu_memory_utilization > 0.88:
            warnings.append(
                f"VLLM_GPU_MEMORY_UTILIZATION={settings.vllm_gpu_memory_utilization} leaves thin "
                "headroom for laptop OS/display VRAM; 0.80-0.85 is recommended on 6 GB GPUs."
            )

    return GpuCompatibilityReport(
        compatible=len(errors) == 0,
        compute_capability=compute_capability,
        vram_mib=vram_mib,
        errors=errors,
        warnings=warnings,
    )


def build_vllm_serve_args(settings: Settings) -> list[str]:
    """Translate validated Settings into official `vllm/vllm-openai` container CLI arguments."""
    if settings.vllm_quantization:
        quant_lower = settings.vllm_quantization.strip().lower()
        if quant_lower in _UNSUPPORTED_CPU_QUANTIZATIONS:
            raise GpuCompatibilityError(
                f"Unsupported VLLM_QUANTIZATION='{settings.vllm_quantization}' for GPU-only vLLM."
            )

    args: list[str] = [
        "--model",
        settings.model_name,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--dtype",
        settings.vllm_dtype,
        "--max-model-len",
        str(settings.vllm_max_model_len),
        "--gpu-memory-utilization",
        f"{settings.vllm_gpu_memory_utilization:.2f}",
        "--max-num-seqs",
        str(settings.vllm_max_num_seqs),
    ]

    if settings.model_revision:
        args.extend(["--revision", settings.model_revision])
    if settings.vllm_quantization:
        args.extend(["--quantization", settings.vllm_quantization.strip()])
    if settings.vllm_enforce_eager:
        args.append("--enforce-eager")

    return args


def main() -> int:
    """Print validated vLLM CLI arguments as JSON for operational inspection."""
    settings = load_settings()
    args = build_vllm_serve_args(settings)
    sys.stdout.write(json.dumps({"image": settings.vllm_image, "args": args}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
