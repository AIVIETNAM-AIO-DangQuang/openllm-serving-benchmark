"""Unit tests for multi-run benchmark comparison reports (Markdown & CSV)."""

from __future__ import annotations

import csv
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.benchmark.compare import (
    CSV_COLUMNS,
    build_comparison_report,
    render_markdown_report,
    write_comparison_outputs,
)
from src.benchmark.config import (
    BenchmarkArtifact,
    BenchmarkConfig,
    ExperimentMetadata,
    HardwareMetadata,
    RawRequestRecord,
)
from src.benchmark.metrics import compute_benchmark_summary
from src.config.settings import Settings
from src.gateway.schemas import ModelProfileResponse


def _make_artifact(
    *,
    run_id: str,
    scenario: str,
    concurrency: int,
    stream: bool,
    gpu_name: str,
    dtype: str = "bfloat16",
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
) -> BenchmarkArtifact:
    settings = Settings(_env_file=None, model_name=model_id, vllm_dtype=dtype)
    cfg = BenchmarkConfig(
        scenario_name=scenario,
        target_base_url="http://127.0.0.1:8080",
        concurrency=concurrency,
        warmup_requests=2,
        total_requests=2,
        stream=stream,
        prompts=["Hello"],
        generation_params={"max_tokens": 64, "temperature": 0.0},
    )
    records = [
        RawRequestRecord(
            request_index=0,
            phase="steady_state",
            prompt_chars=5,
            dispatch_monotonic_s=1.0,
            first_token_monotonic_s=1.1 if stream else None,
            end_monotonic_s=2.0,
            success=True,
            timed_out=False,
            http_status=200,
            prompt_tokens=10,
            completion_tokens=20,
            ttft_ms=100.0 if stream else None,
            e2e_latency_ms=1000.0,
            itl_ms=(900.0 / 19.0) if stream else None,
        )
    ]
    summary = compute_benchmark_summary(records)
    now = datetime.now(UTC)
    meta = ExperimentMetadata(
        run_id=run_id,
        started_at_utc=now,
        completed_at_utc=now,
        git_commit="abc1234",
        model_profile=ModelProfileResponse(
            model_id=model_id,
            model_revision="main",
            status="ready",
            model_load_time_seconds=25.0,
            gpu_device=gpu_name,
            serving_config=settings.to_serving_config_snapshot(),
        ),
        hardware=HardwareMetadata(
            gpu_name=gpu_name,
            gpu_vram_mib=6144,
            os_info="Linux",
            metadata_source="api_and_local",
        ),
        benchmark_config=cfg,
        model_load_time_seconds=25.0,
        warmup_duration_seconds=1.5,
        steady_state_wall_seconds=1.0,
    )
    return BenchmarkArtifact(metadata=meta, summary=summary, raw_records=records)


@pytest.mark.unit
def test_comparison_report_preserves_na_detects_mismatches_and_exports_md_csv(
    tmp_path: Path,
) -> None:
    run_c1_stream = _make_artifact(
        run_id="run-1",
        scenario="c1-stream",
        concurrency=1,
        stream=True,
        gpu_name="NVIDIA GeForce RTX 3060 Laptop GPU",
    )
    run_c4_sync = _make_artifact(
        run_id="run-2",
        scenario="c4-sync",
        concurrency=4,
        stream=False,
        gpu_name="NVIDIA L4",
    )

    report = build_comparison_report([run_c4_sync, run_c1_stream], report_name="sweep-test")

    # Sorted by ascending concurrency
    assert [row.concurrency for row in report.runs] == [1, 4]
    assert any("gpu_name" in w for w in report.mismatch_warnings)
    assert any("stream" in w for w in report.mismatch_warnings)

    md_text = render_markdown_report(report)
    assert "## 1. Run Metadata & Hardware Context" in md_text
    assert "## 2. Environment Mismatch Warnings" in md_text
    assert "## 3. Steady-State Performance Comparison" in md_text
    assert "## 4. Warm-up vs Steady-State Separation" in md_text
    assert "## 5. Methodology & Known Limitations" in md_text
    assert "coordinated omission" in md_text.lower()
    assert "N/A" in md_text

    md_path, csv_path = write_comparison_outputs(report, out_dir=tmp_path)
    assert md_path.exists()
    assert csv_path.exists()

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2
    assert tuple(rows[0].keys()) == CSV_COLUMNS
    # Sync run must keep TTFT & ITL as literal "N/A", never "0"
    assert rows[1]["ttft_p50_ms"] == "N/A"
    assert rows[1]["itl_p50_ms"] == "N/A"
