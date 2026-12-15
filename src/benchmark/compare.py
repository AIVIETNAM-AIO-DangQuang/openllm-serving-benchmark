"""Multi-run benchmark comparison CLI producing structured Markdown and CSV reports."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.benchmark.config import BenchmarkArtifact, BenchmarkRunRow, ComparisonReport

CSV_COLUMNS: tuple[str, ...] = (
    "run_id",
    "scenario_name",
    "model_id",
    "gpu_name",
    "gpu_vram_mib",
    "dtype",
    "max_model_len",
    "gpu_memory_utilization",
    "stream",
    "workload_mode",
    "concurrency",
    "warmup_requests",
    "total_requests",
    "successful_requests",
    "failed_requests",
    "timeout_requests",
    "model_load_time_s",
    "steady_state_wall_s",
    "ttft_p50_ms",
    "ttft_p90_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "e2e_p50_ms",
    "e2e_p90_ms",
    "e2e_p95_ms",
    "e2e_p99_ms",
    "itl_p50_ms",
    "itl_p95_ms",
    "output_tps",
    "aggregate_tps",
    "successful_rps",
    "attempted_rps",
    "error_rate_pct",
    "timeout_rate_pct",
)

METHODOLOGY_TEXT = (
    "All metrics are computed strictly on the steady-state phase, excluding model load time "
    "and all warm-up requests. Workload generation follows a closed-loop fixed-concurrency (C) "
    "model driven by headless Locust virtual users draining a bounded deterministic prompt queue. "
    "Latency percentiles (P50, P90, P95, P99) use standard R-7 linear interpolation over "
    "successful requests only (failed and timed-out requests are tracked via Error Rate and "
    "Timeout Rate). TTFT is client-observed arrival of the first non-empty SSE `event: token` "
    "chunk; ITL is `(t_end - t_first) / (O_i - 1)` for streaming responses with `O_i > 1`; "
    "non-streaming TTFT/ITL and unavailable metrics are explicitly reported as `N/A`."
)

DEFAULT_LIMITATIONS: list[str] = [
    "Closed-loop workload limitation (coordinated omission): virtual users dispatch the next "
    "request only after the previous request finishes or times out; under constant open-loop "
    "external arrival rates, queueing tail latency (P95/P99) can be higher.",
    "Client-observed TTFT and E2E latency include local loopback/LAN transport and FastAPI "
    "gateway forwarding overhead in addition to raw vLLM GPU compute time.",
    "Single-node laptop/workstation GPUs (e.g., RTX 3060 Laptop 6 GB) may experience thermal "
    "throttling or shared OS/display VRAM contention across long sweeps.",
    "Token counts depend on upstream vLLM reporting (`stream_options.include_usage=true`); when "
    "unavailable, throughput fields are reported as `N/A` rather than estimated silently.",
]


def _fmt_num(value: float | int | None, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def _artifact_to_row(artifact: BenchmarkArtifact) -> BenchmarkRunRow:
    meta = artifact.metadata
    cfg = meta.benchmark_config
    srv = meta.model_profile.serving_config
    hw = meta.hardware
    s = artifact.summary

    return BenchmarkRunRow(
        run_id=meta.run_id,
        scenario_name=cfg.scenario_name,
        model_id=meta.model_profile.model_id,
        gpu_name=hw.gpu_name,
        gpu_vram_mib=hw.gpu_vram_mib,
        dtype=srv.dtype,
        max_model_len=srv.max_model_len,
        gpu_memory_utilization=srv.gpu_memory_utilization,
        stream=cfg.stream,
        workload_mode=cfg.workload_mode,
        concurrency=cfg.concurrency,
        warmup_requests=cfg.warmup_requests,
        total_requests=s.total_requests,
        successful_requests=s.successful_requests,
        failed_requests=s.failed_requests,
        timeout_requests=s.timeout_requests,
        model_load_time_s=meta.model_load_time_seconds,
        warmup_duration_s=meta.warmup_duration_seconds,
        steady_state_wall_s=s.steady_state_wall_seconds,
        ttft_p50_ms=s.ttft.p50_ms,
        ttft_p90_ms=s.ttft.p90_ms,
        ttft_p95_ms=s.ttft.p95_ms,
        ttft_p99_ms=s.ttft.p99_ms,
        e2e_p50_ms=s.e2e_latency.p50_ms,
        e2e_p90_ms=s.e2e_latency.p90_ms,
        e2e_p95_ms=s.e2e_latency.p95_ms,
        e2e_p99_ms=s.e2e_latency.p99_ms,
        itl_p50_ms=s.itl.p50_ms,
        itl_p95_ms=s.itl.p95_ms,
        output_tps=s.output_tokens_per_second,
        aggregate_tps=s.aggregate_throughput_tokens_per_second,
        successful_rps=s.successful_rps,
        attempted_rps=s.attempted_rps,
        error_rate_pct=s.error_rate_percent,
        timeout_rate_pct=s.timeout_rate_percent,
    )


def _detect_mismatches(artifacts: list[BenchmarkArtifact]) -> list[str]:
    if len(artifacts) <= 1:
        return []

    warnings: list[str] = []
    checks: list[tuple[str, set[str]]] = [
        ("model_id", {a.metadata.model_profile.model_id for a in artifacts}),
        ("gpu_name", {str(a.metadata.hardware.gpu_name or "N/A") for a in artifacts}),
        ("dtype", {a.metadata.model_profile.serving_config.dtype for a in artifacts}),
        (
            "max_model_len",
            {str(a.metadata.model_profile.serving_config.max_model_len) for a in artifacts},
        ),
        ("stream", {str(a.metadata.benchmark_config.stream) for a in artifacts}),
        (
            "generation_params",
            {
                json.dumps(a.metadata.benchmark_config.generation_params, sort_keys=True)
                for a in artifacts
            },
        ),
    ]
    for label, distinct_values in checks:
        if len(distinct_values) > 1:
            warnings.append(
                f"Context mismatch across runs for `{label}`: {sorted(distinct_values)}."
            )
    return warnings


def build_comparison_report(
    artifacts: list[BenchmarkArtifact],
    *,
    report_name: str,
) -> ComparisonReport:
    """Build a ComparisonReport model from one or more BenchmarkArtifact objects."""
    if not artifacts:
        raise ValueError("At least one benchmark artifact is required to build a comparison.")

    ordered = sorted(
        artifacts,
        key=lambda a: (
            a.metadata.benchmark_config.concurrency,
            a.metadata.benchmark_config.scenario_name,
            a.metadata.run_id,
        ),
    )
    rows = [_artifact_to_row(a) for a in ordered]
    warnings = _detect_mismatches(ordered)
    return ComparisonReport(
        report_name=report_name,
        generated_at_utc=datetime.now(UTC),
        runs=rows,
        mismatch_warnings=warnings,
        methodology_notes=METHODOLOGY_TEXT,
        limitations=list(DEFAULT_LIMITATIONS),
    )


def render_markdown_report(report: ComparisonReport) -> str:
    """Render ComparisonReport into structured GitHub-Flavored Markdown."""
    lines: list[str] = [
        f"# Benchmark Comparison Report: {report.report_name}",
        "",
        f"**Generated (UTC)**: `{report.generated_at_utc.isoformat()}`  ",
        f"**Runs Compared**: `{len(report.runs)}`",
        "",
        "## 1. Run Metadata & Hardware Context",
        "",
        "| Run ID | Scenario | Model | GPU (VRAM MiB) | Dtype | Max Len | GPU Util | Mode |",
        "|--------|----------|-------|----------------|-------|---------|----------|------|",
    ]
    for row in report.runs:
        gpu_label = row.gpu_name or "N/A"
        vram_label = f"{row.gpu_vram_mib} MiB" if row.gpu_vram_mib is not None else "N/A"
        mode_label = "SSE stream" if row.stream else "Sync"
        lines.append(
            f"| `{row.run_id}` | `{row.scenario_name}` | `{row.model_id}` | "
            f"{gpu_label} ({vram_label}) | `{row.dtype}` | {row.max_model_len} | "
            f"{row.gpu_memory_utilization:.2f} | {mode_label} |"
        )

    lines.extend(["", "## 2. Environment Mismatch Warnings", ""])
    if report.mismatch_warnings:
        for warning in report.mismatch_warnings:
            lines.append(f"- **WARNING**: {warning}")
    else:
        lines.append("- No hardware, model, serving-config, or generation-parameter mismatches.")

    lines.extend(
        [
            "",
            "## 3. Steady-State Performance Comparison",
            "",
            "| Scenario | C | N_ok / N | TTFT P50 / P95 / P99 (ms) | E2E P50 / P95 / P99 (ms) | "
            "ITL P50 / P95 (ms) | Out TPS | Agg TPS | Succ / Att RPS | Err % | Timeout % |",
            "|----------|---|----------|---------------------------|--------------------------|"
            "--------------------|---------|---------|----------------|-------|-----------|",
        ]
    )
    for row in report.runs:
        ttft_str = (
            f"{_fmt_num(row.ttft_p50_ms)} / {_fmt_num(row.ttft_p95_ms)} / "
            f"{_fmt_num(row.ttft_p99_ms)}"
        )
        e2e_str = (
            f"{_fmt_num(row.e2e_p50_ms)} / {_fmt_num(row.e2e_p95_ms)} / "
            f"{_fmt_num(row.e2e_p99_ms)}"
        )
        itl_str = f"{_fmt_num(row.itl_p50_ms)} / {_fmt_num(row.itl_p95_ms)}"
        rps_str = f"{_fmt_num(row.successful_rps, 3)} / {_fmt_num(row.attempted_rps, 3)}"
        lines.append(
            f"| `{row.scenario_name}` | {row.concurrency} | "
            f"{row.successful_requests}/{row.total_requests} | {ttft_str} | {e2e_str} | "
            f"{itl_str} | {_fmt_num(row.output_tps)} | {_fmt_num(row.aggregate_tps)} | "
            f"{rps_str} | {_fmt_num(row.error_rate_pct)}% | {_fmt_num(row.timeout_rate_pct)}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Warm-up vs Steady-State Separation",
            "",
            "| Scenario | Model Load Time (s) | Warm-up Requests | Warm-up Duration (s) | "
            "Steady-State Requests | Steady-State Wall (s) |",
            "|----------|---------------------|------------------|----------------------|"
            "-----------------------|-----------------------|",
        ]
    )
    for row in report.runs:
        lines.append(
            f"| `{row.scenario_name}` | {_fmt_num(row.model_load_time_s)} | "
            f"{row.warmup_requests} | {_fmt_num(row.warmup_duration_s)} | "
            f"{row.total_requests} | {_fmt_num(row.steady_state_wall_s)} |"
        )

    lines.extend(
        [
            "",
            "## 5. Methodology & Known Limitations",
            "",
            report.methodology_notes,
            "",
            "**Known Limitations**:",
            "",
        ]
    )
    for item in report.limitations:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def write_comparison_outputs(
    report: ComparisonReport,
    *,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Write `<report_name>.md` and `<report_name>.csv` to out_dir."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    md_path = target_dir / f"{report.report_name}.md"
    csv_path = target_dir / f"{report.report_name}.csv"

    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in report.runs:
            dumped: dict[str, Any] = row.model_dump()
            csv_row = {
                col: ("N/A" if dumped.get(col) is None else dumped[col]) for col in CSV_COLUMNS
            }
            writer.writerow(csv_row)

    return md_path, csv_path


def load_benchmark_artifact(path: str | Path) -> BenchmarkArtifact:
    """Load and validate a BenchmarkArtifact JSON file."""
    file_path = Path(path)
    return BenchmarkArtifact.model_validate_json(file_path.read_text(encoding="utf-8"))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare one or more benchmark JSON runs and export Markdown + CSV reports."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Paths to benchmark JSON artifact files.",
    )
    parser.add_argument(
        "--out-dir",
        default="benchmarks/reports",
        help="Output directory for Markdown and CSV reports (default: benchmarks/reports).",
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Report filename stem (without extension).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m src.benchmark.compare`."""
    args = _parse_args(argv)
    artifacts = [load_benchmark_artifact(path) for path in args.inputs]
    report = build_comparison_report(artifacts, report_name=args.name)
    md_path, csv_path = write_comparison_outputs(report, out_dir=args.out_dir)
    sys.stdout.write(
        json.dumps(
            {
                "ok": True,
                "report_name": report.report_name,
                "runs_compared": len(report.runs),
                "mismatch_warnings": report.mismatch_warnings,
                "markdown_path": str(md_path),
                "csv_path": str(csv_path),
            },
            indent=2,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
