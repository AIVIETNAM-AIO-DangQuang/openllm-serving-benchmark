"""CLI benchmark runner orchestrating pre-flight, warm-up, Locust steady-state, and JSON export."""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import httpx

from src.benchmark.config import (
    BenchmarkArtifact,
    BenchmarkConfig,
    ExperimentMetadata,
    RawRequestRecord,
    load_benchmark_config,
)
from src.benchmark.locust_driver import ClientFactory, run_closed_loop_locust
from src.benchmark.metadata import (
    fetch_preflight_model_profile,
    get_git_commit,
    merge_hardware_metadata,
    probe_local_hardware,
)
from src.benchmark.metrics import compute_benchmark_summary
from src.benchmark.sse_client import execute_benchmark_request
from src.monitoring.logging import configure_logging, get_logger


def _run_warmup_phase(
    config: BenchmarkConfig,
    *,
    client: httpx.Client,
) -> tuple[list[RawRequestRecord], float]:
    """Execute and drain all configured warm-up requests before opening steady-state window."""
    if config.warmup_requests == 0:
        return [], 0.0

    start_s = time.perf_counter()
    warmup_records: list[RawRequestRecord] = []
    prompt_count = len(config.prompts)
    for idx in range(config.warmup_requests):
        rec = execute_benchmark_request(
            client=client,
            request_index=idx,
            phase="warmup",
            prompt=config.prompts[idx % prompt_count],
            generation_params=config.generation_params,
            stream=config.stream,
            timeout_seconds=config.request_timeout_seconds,
        )
        warmup_records.append(rec)
    duration_s = max(0.0, time.perf_counter() - start_s)
    return warmup_records, duration_s


def run_benchmark(
    config: BenchmarkConfig,
    *,
    client_factory: ClientFactory | None = None,
) -> tuple[BenchmarkArtifact, Path]:
    """Execute a complete reproducible benchmark scenario and persist JSON artifact."""
    logger = get_logger("openllm.benchmark.runner")
    make_client: ClientFactory = (
        client_factory
        if client_factory is not None
        else lambda: httpx.Client(base_url=config.target_base_url)
    )

    started_at = datetime.now(UTC)
    run_id = f"{started_at.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"

    with make_client() as preflight_client:
        model_profile = fetch_preflight_model_profile(
            preflight_client,
            timeout_seconds=min(10.0, config.request_timeout_seconds),
        )
        local_hw = probe_local_hardware()
        hardware = merge_hardware_metadata(local_hw, model_profile, config.hardware_override)

        logger.info(
            "benchmark_warmup_started",
            run_id=run_id,
            scenario=config.scenario_name,
            warmup_requests=config.warmup_requests,
        )
        warmup_records, warmup_duration_s = _run_warmup_phase(config, client=preflight_client)

    logger.info(
        "benchmark_steady_state_started",
        run_id=run_id,
        scenario=config.scenario_name,
        concurrency=config.concurrency,
        total_requests=config.total_requests,
        stream=config.stream,
    )
    steady_records = run_closed_loop_locust(config, client_factory=make_client)

    completed_at = datetime.now(UTC)
    all_records = [*warmup_records, *steady_records]
    summary = compute_benchmark_summary(all_records)

    metadata = ExperimentMetadata(
        run_id=run_id,
        started_at_utc=started_at,
        completed_at_utc=completed_at,
        git_commit=get_git_commit(),
        model_profile=model_profile,
        hardware=hardware,
        benchmark_config=config,
        model_load_time_seconds=model_profile.model_load_time_seconds,
        warmup_duration_seconds=round(warmup_duration_s, 4),
        steady_state_wall_seconds=round(summary.steady_state_wall_seconds, 4),
    )
    artifact = BenchmarkArtifact(
        schema_version="1.0.0",
        metadata=metadata,
        summary=summary,
        raw_records=all_records,
    )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}_{config.scenario_name}.json"
    out_path.write_text(artifact.model_dump_json(indent=2) + "\n", encoding="utf-8")

    logger.info(
        "benchmark_completed",
        run_id=run_id,
        output_path=str(out_path),
        successful_requests=summary.successful_requests,
        failed_requests=summary.failed_requests,
        error_rate_percent=round(summary.error_rate_percent, 2),
    )
    return artifact, out_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a reproducible closed-loop LLM benchmark scenario using Locust."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a versioned benchmark YAML scenario config.",
    )
    parser.add_argument(
        "--target-base-url",
        default=None,
        help="Optional override for target_base_url in the YAML config.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Structured log verbosity (default: INFO).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m src.benchmark.runner`."""
    args = _parse_args(argv)
    configure_logging(args.log_level, stream=sys.stderr)

    config = load_benchmark_config(args.config)
    if args.target_base_url:
        config = config.model_copy(update={"target_base_url": args.target_base_url.rstrip("/")})

    artifact, out_path = run_benchmark(config)
    sys.stdout.write(
        json.dumps(
            {
                "ok": True,
                "run_id": artifact.metadata.run_id,
                "scenario_name": config.scenario_name,
                "output_file": str(out_path),
                "summary": artifact.summary.model_dump(mode="json"),
            },
            indent=2,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
