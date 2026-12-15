"""Hardware, git, and API /model metadata collectors for reproducible benchmark runs."""

from __future__ import annotations

import os
import platform
import subprocess

import httpx
import psutil

from src.benchmark.config import HardwareMetadata, MetadataSource
from src.gateway.schemas import ModelProfileResponse


def _probe_nvidia_smi() -> tuple[str | None, int | None, str | None]:
    """Query local NVIDIA GPU name, VRAM (MiB), and driver version via nvidia-smi."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None, None

    if proc.returncode != 0:
        return None, None, None

    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 3:
            gpu_name = parts[0] or None
            try:
                vram_mib: int | None = int(float(parts[1]))
            except ValueError:
                vram_mib = None
            driver_ver = parts[2] or None
            return gpu_name, vram_mib, driver_ver
    return None, None, None


def probe_local_hardware() -> HardwareMetadata:
    """Inspect local host GPU (if present), CPU, RAM, and OS without failing on CPU-only hosts."""
    gpu_name, gpu_vram_mib, gpu_driver = _probe_nvidia_smi()
    cpu_model = platform.processor() or platform.machine() or None
    cpu_cores = os.cpu_count()
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    os_info = f"{platform.system()} {platform.release()} ({platform.machine()})"
    source: MetadataSource = "auto_local" if gpu_name is not None else "partial"

    return HardwareMetadata(
        gpu_name=gpu_name,
        gpu_vram_mib=gpu_vram_mib,
        gpu_driver_version=gpu_driver,
        cpu_model=cpu_model,
        cpu_cores=cpu_cores,
        system_ram_gb=ram_gb,
        os_info=os_info,
        metadata_source=source,
    )


def merge_hardware_metadata(
    local_hw: HardwareMetadata,
    model_profile: ModelProfileResponse,
    override: HardwareMetadata | None,
) -> HardwareMetadata:
    """Resolve HardwareMetadata preferring override, then live local nvidia-smi, then API label."""
    if override is not None:
        return override.model_copy(update={"metadata_source": "config_override"})

    gpu_name = local_hw.gpu_name or model_profile.gpu_device
    source: MetadataSource
    if local_hw.gpu_name and model_profile.gpu_device:
        source = "api_and_local"
    elif local_hw.gpu_name is not None:
        source = "auto_local"
    elif model_profile.gpu_device is not None:
        source = "api_and_local"
    else:
        source = "partial"

    return local_hw.model_copy(update={"gpu_name": gpu_name, "metadata_source": source})


def get_git_commit() -> str | None:
    """Return short HEAD git commit hash if inside a repository with commits, else None."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    commit = proc.stdout.strip()
    return commit or None


def fetch_preflight_model_profile(
    client: httpx.Client,
    *,
    timeout_seconds: float = 10.0,
) -> ModelProfileResponse:
    """Verify GET /ready == 200 and fetch GET /model metadata before starting benchmark."""
    ready_resp = client.get("/ready", timeout=timeout_seconds)
    if ready_resp.status_code != 200:
        raise RuntimeError(
            f"Target gateway is not ready (GET /ready returned HTTP {ready_resp.status_code})."
        )

    model_resp = client.get("/model", timeout=timeout_seconds)
    if model_resp.status_code != 200:
        raise RuntimeError(
            f"Failed to fetch model metadata (GET /model returned HTTP {model_resp.status_code})."
        )
    return ModelProfileResponse.model_validate(model_resp.json())
