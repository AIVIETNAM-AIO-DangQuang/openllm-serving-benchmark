"""Deterministic unit tests for all 9 benchmark metrics, R-7 percentiles, configs, and metadata."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from src.benchmark.config import (
    BenchmarkConfig,
    HardwareMetadata,
    RawRequestRecord,
    load_benchmark_config,
)
from src.benchmark.metadata import merge_hardware_metadata, probe_local_hardware
from src.benchmark.metrics import compute_benchmark_summary, percentile_r7
from src.config.settings import Settings
from src.gateway.schemas import ModelProfileResponse

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.mark.unit
def test_percentile_r7_matches_hand_computed_reference() -> None:
    sample = [10.0, 20.0, 30.0, 40.0, 50.0]
    # k = (p/100) * (5 - 1): P50 -> k=2.0 (30.0), P90 -> k=3.6 (46.0),
    # P95 -> k=3.8 (48.0), P99 -> k=3.96 (49.6)
    assert percentile_r7(sample, 50.0) == pytest.approx(30.0, abs=1e-6)
    assert percentile_r7(sample, 90.0) == pytest.approx(46.0, abs=1e-6)
    assert percentile_r7(sample, 95.0) == pytest.approx(48.0, abs=1e-6)
    assert percentile_r7(sample, 99.0) == pytest.approx(49.6, abs=1e-6)
    assert percentile_r7([42.5], 99.0) == pytest.approx(42.5, abs=1e-6)
    assert percentile_r7([], 50.0) is None


@pytest.mark.unit
def test_compute_benchmark_summary_all_9_metrics_and_warmup_exclusion() -> None:
    records = [
        # Warm-up record with huge latency MUST be excluded from steady-state stats
        RawRequestRecord(
            request_index=0,
            phase="warmup",
            prompt_chars=20,
            dispatch_monotonic_s=0.0,
            first_token_monotonic_s=5.0,
            end_monotonic_s=10.0,
            success=True,
            timed_out=False,
            http_status=200,
            prompt_tokens=100,
            completion_tokens=100,
            ttft_ms=5000.0,
            e2e_latency_ms=10000.0,
            itl_ms=50.50505,
        ),
        # Steady-state req 0: t=[10.0, 10.1, 11.0], I=10, O=10 -> TTFT=100, E2E=1000, ITL=900/9=100
        RawRequestRecord(
            request_index=0,
            phase="steady_state",
            prompt_chars=20,
            dispatch_monotonic_s=10.0,
            first_token_monotonic_s=10.1,
            end_monotonic_s=11.0,
            success=True,
            timed_out=False,
            http_status=200,
            prompt_tokens=10,
            completion_tokens=10,
            ttft_ms=100.0,
            e2e_latency_ms=1000.0,
            itl_ms=100.0,
        ),
        # Steady-state req 1: t=[10.5, 10.7, 12.5], I=20, O=20 -> TTFT=200, E2E=2000, ITL=1800/19
        RawRequestRecord(
            request_index=1,
            phase="steady_state",
            prompt_chars=40,
            dispatch_monotonic_s=10.5,
            first_token_monotonic_s=10.7,
            end_monotonic_s=12.5,
            success=True,
            timed_out=False,
            http_status=200,
            prompt_tokens=20,
            completion_tokens=20,
            ttft_ms=200.0,
            e2e_latency_ms=2000.0,
            itl_ms=1800.0 / 19.0,
        ),
        # Steady-state req 2: timeout failure at t=[11.0, 14.0]
        RawRequestRecord(
            request_index=2,
            phase="steady_state",
            prompt_chars=20,
            dispatch_monotonic_s=11.0,
            first_token_monotonic_s=None,
            end_monotonic_s=14.0,
            success=False,
            timed_out=True,
            http_status=504,
            error_type="timeout",
            error_message="Timed out",
        ),
        # Steady-state req 3: upstream error at t=[12.0, 12.2]
        RawRequestRecord(
            request_index=3,
            phase="steady_state",
            prompt_chars=20,
            dispatch_monotonic_s=12.0,
            first_token_monotonic_s=None,
            end_monotonic_s=12.2,
            success=False,
            timed_out=False,
            http_status=503,
            error_type="upstream_unavailable",
            error_message="HTTP 503",
        ),
    ]

    summary = compute_benchmark_summary(records)

    # T_wall = max(end) - min(dispatch) across steady-state = 14.0 - 10.0 = 4.0s
    assert summary.total_requests == 4
    assert summary.successful_requests == 2
    assert summary.failed_requests == 2
    assert summary.timeout_requests == 1
    assert summary.error_breakdown == {"timeout": 1, "upstream_unavailable": 1}
    assert summary.steady_state_wall_seconds == pytest.approx(4.0, abs=1e-6)

    # TTFT over [100.0, 200.0]
    assert summary.ttft.count == 2
    assert summary.ttft.p50_ms == pytest.approx(150.0, abs=1e-6)
    assert summary.ttft.p95_ms == pytest.approx(195.0, abs=1e-6)
    assert summary.ttft.p99_ms == pytest.approx(199.0, abs=1e-6)

    # E2E over [1000.0, 2000.0] (failed/timeout excluded!)
    assert summary.e2e_latency.count == 2
    assert summary.e2e_latency.p50_ms == pytest.approx(1500.0, abs=1e-6)
    assert summary.e2e_latency.p90_ms == pytest.approx(1900.0, abs=1e-6)

    # ITL over [1800/19, 100.0]
    assert summary.itl.count == 2
    assert summary.itl.p50_ms == pytest.approx((1800.0 / 19.0 + 100.0) / 2.0, abs=1e-6)

    # Throughput & RPS: sum(O)=30, sum(I+O)=60, T_wall=4.0
    assert summary.output_tokens_per_second == pytest.approx(30.0 / 4.0, abs=1e-6)
    assert summary.aggregate_throughput_tokens_per_second == pytest.approx(60.0 / 4.0, abs=1e-6)
    assert summary.successful_rps == pytest.approx(2.0 / 4.0, abs=1e-6)
    assert summary.attempted_rps == pytest.approx(4.0 / 4.0, abs=1e-6)
    assert summary.error_rate_percent == pytest.approx(50.0, abs=1e-6)
    assert summary.timeout_rate_percent == pytest.approx(25.0, abs=1e-6)


@pytest.mark.unit
def test_edge_cases_non_streaming_zero_one_token_missing_prompt_tokens_and_all_failed() -> None:
    # Edge 1: Non-streaming & missing prompt_tokens -> TTFT, ITL, Aggregate TPS must be None
    non_stream = [
        RawRequestRecord(
            request_index=0,
            phase="steady_state",
            prompt_chars=10,
            dispatch_monotonic_s=1.0,
            first_token_monotonic_s=None,
            end_monotonic_s=2.0,
            success=True,
            timed_out=False,
            http_status=200,
            prompt_tokens=None,
            completion_tokens=10,
            ttft_ms=None,
            e2e_latency_ms=1000.0,
            itl_ms=None,
        )
    ]
    s1 = compute_benchmark_summary(non_stream)
    assert s1.ttft.p50_ms is None
    assert s1.itl.p50_ms is None
    assert s1.output_tokens_per_second == pytest.approx(10.0, abs=1e-6)
    assert s1.aggregate_throughput_tokens_per_second is None

    # Edge 2: O_i = 0 and O_i = 1 -> ITL must be None (no divide-by-zero)
    tiny_tokens = [
        RawRequestRecord(
            request_index=0,
            phase="steady_state",
            prompt_chars=10,
            dispatch_monotonic_s=1.0,
            first_token_monotonic_s=None,
            end_monotonic_s=1.2,
            success=True,
            timed_out=False,
            http_status=200,
            prompt_tokens=5,
            completion_tokens=0,
            ttft_ms=None,
            e2e_latency_ms=200.0,
            itl_ms=None,
        ),
        RawRequestRecord(
            request_index=1,
            phase="steady_state",
            prompt_chars=10,
            dispatch_monotonic_s=1.2,
            first_token_monotonic_s=1.3,
            end_monotonic_s=1.4,
            success=True,
            timed_out=False,
            http_status=200,
            prompt_tokens=5,
            completion_tokens=1,
            ttft_ms=100.0,
            e2e_latency_ms=200.0,
            itl_ms=None,
        ),
    ]
    s2 = compute_benchmark_summary(tiny_tokens)
    assert s2.ttft.count == 1
    assert s2.ttft.p50_ms == pytest.approx(100.0, abs=1e-6)
    assert s2.itl.count == 0
    assert s2.itl.p50_ms is None

    # Edge 3: All failed (N_ok == 0) -> Error Rate = 100%, latency & throughput None (never 0 ms)
    all_failed = [
        RawRequestRecord(
            request_index=0,
            phase="steady_state",
            prompt_chars=10,
            dispatch_monotonic_s=1.0,
            end_monotonic_s=2.0,
            success=False,
            timed_out=True,
            error_type="timeout",
        )
    ]
    s3 = compute_benchmark_summary(all_failed)
    assert s3.successful_requests == 0
    assert s3.error_rate_percent == pytest.approx(100.0, abs=1e-6)
    assert s3.timeout_rate_percent == pytest.approx(100.0, abs=1e-6)
    assert s3.e2e_latency.p50_ms is None
    assert s3.ttft.p50_ms is None
    assert s3.output_tokens_per_second is None
    assert s3.successful_rps == pytest.approx(0.0, abs=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize(
    "overrides",
    [
        {"concurrency": 0},
        {"total_requests": 0},
        {"warmup_requests": -1},
        {"prompts": []},
        {"prompts": ["   "]},
        {"target_base_url": "ftp://bad"},
        {"workload_mode": "open_loop"},
        {"request_timeout_seconds": 0.0},
        {"generation_params": {"unknown": 1}},
    ],
)
def test_benchmark_config_rejects_invalid_scenarios(overrides: dict[str, object]) -> None:
    base: dict[str, object] = {
        "scenario_name": "valid",
        "target_base_url": "http://127.0.0.1:8080",
        "concurrency": 2,
        "total_requests": 10,
        "prompts": ["Hello"],
    }
    base.update(overrides)
    with pytest.raises(ValidationError):
        BenchmarkConfig.model_validate(base)


@pytest.mark.unit
def test_all_versioned_yaml_configs_parse_cleanly() -> None:
    config_dir = REPO_ROOT / "benchmarks" / "configs"
    yaml_files = sorted(config_dir.glob("*.yaml"))
    assert len(yaml_files) >= 5

    for path in yaml_files:
        cfg = load_benchmark_config(path)
        assert cfg.workload_mode == "closed_loop"
        assert cfg.generation_params.get("temperature") == 0.0
        assert len(cfg.prompts) >= 1


@pytest.mark.unit
def test_hardware_metadata_probe_and_override_merge(
    monkeypatch: pytest.MonkeyPatch,
    test_settings: Settings,
) -> None:
    fake_proc = MagicMock(returncode=0, stdout="NVIDIA GeForce RTX 3060 Laptop GPU, 6144, 573.44\n")
    monkeypatch.setattr("src.benchmark.metadata.subprocess.run", lambda *a, **k: fake_proc)

    local_hw = probe_local_hardware()
    assert local_hw.gpu_name == "NVIDIA GeForce RTX 3060 Laptop GPU"
    assert local_hw.gpu_vram_mib == 6144

    profile = ModelProfileResponse(
        model_id=test_settings.model_name,
        model_revision="main",
        status="ready",
        gpu_device=None,
        serving_config=test_settings.to_serving_config_snapshot(),
    )
    merged_auto = merge_hardware_metadata(local_hw, profile, None)
    assert merged_auto.metadata_source == "auto_local"
    assert merged_auto.gpu_name == "NVIDIA GeForce RTX 3060 Laptop GPU"

    # Local nvidia-smi takes precedence over a stale API label
    profile_with_label = profile.model_copy(update={"gpu_device": "Stale Label GPU"})
    merged_prefer_local = merge_hardware_metadata(local_hw, profile_with_label, None)
    assert merged_prefer_local.gpu_name == "NVIDIA GeForce RTX 3060 Laptop GPU"
    assert merged_prefer_local.metadata_source == "api_and_local"

    # Remote non-GPU client falls back to API label when nvidia-smi finds no GPU
    no_gpu_hw = local_hw.model_copy(update={"gpu_name": None, "gpu_vram_mib": None})
    merged_remote_fallback = merge_hardware_metadata(no_gpu_hw, profile_with_label, None)
    assert merged_remote_fallback.gpu_name == "Stale Label GPU"
    assert merged_remote_fallback.metadata_source == "api_and_local"

    override = HardwareMetadata(
        gpu_name="Remote A10G",
        gpu_vram_mib=24576,
        os_info="Ubuntu 22.04",
        metadata_source="config_override",
    )
    merged_override = merge_hardware_metadata(local_hw, profile, override)
    assert merged_override.gpu_name == "Remote A10G"
    assert merged_override.metadata_source == "config_override"
