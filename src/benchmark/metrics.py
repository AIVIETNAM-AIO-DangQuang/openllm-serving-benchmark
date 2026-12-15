"""Pure-Python benchmark metrics & R-7 linear-interpolation percentile engine."""

from __future__ import annotations

import math
from collections import Counter

from src.benchmark.config import BenchmarkSummary, LatencyDistribution, RawRequestRecord


def percentile_r7(sorted_values: list[float], p: float) -> float | None:
    """Compute exact R-7 linear interpolation percentile for sorted_values and p in [0, 100]."""
    n = len(sorted_values)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_values[0])

    k = (p / 100.0) * (n - 1)
    floor_idx = math.floor(k)
    ceil_idx = math.ceil(k)
    if floor_idx == ceil_idx:
        return float(sorted_values[floor_idx])
    weight = k - floor_idx
    return float(
        sorted_values[floor_idx] + weight * (sorted_values[ceil_idx] - sorted_values[floor_idx])
    )


def compute_latency_distribution(values: list[float]) -> LatencyDistribution:
    """Compute count, mean, min, max, and R-7 P50/P90/P95/P99 for a numeric sample."""
    if not values:
        return LatencyDistribution(
            count=0,
            mean_ms=None,
            min_ms=None,
            max_ms=None,
            p50_ms=None,
            p90_ms=None,
            p95_ms=None,
            p99_ms=None,
        )

    ordered = sorted(float(v) for v in values)
    return LatencyDistribution(
        count=len(ordered),
        mean_ms=sum(ordered) / len(ordered),
        min_ms=ordered[0],
        max_ms=ordered[-1],
        p50_ms=percentile_r7(ordered, 50.0),
        p90_ms=percentile_r7(ordered, 90.0),
        p95_ms=percentile_r7(ordered, 95.0),
        p99_ms=percentile_r7(ordered, 99.0),
    )


def compute_benchmark_summary(records: list[RawRequestRecord]) -> BenchmarkSummary:
    """Compute all 9 specification benchmark metrics strictly on phase='steady_state' records."""
    steady = [rec for rec in records if rec.phase == "steady_state"]
    total_requests = len(steady)

    if total_requests == 0:
        empty_dist = compute_latency_distribution([])
        return BenchmarkSummary(
            total_requests=0,
            successful_requests=0,
            failed_requests=0,
            timeout_requests=0,
            error_breakdown={},
            steady_state_wall_seconds=0.0,
            ttft=empty_dist,
            e2e_latency=empty_dist,
            itl=empty_dist,
            output_tokens_per_second=None,
            mean_per_request_output_tps=None,
            mean_per_request_decode_tps=None,
            aggregate_throughput_tokens_per_second=None,
            successful_rps=None,
            attempted_rps=None,
            error_rate_percent=0.0,
            timeout_rate_percent=0.0,
        )

    wall_start = min(rec.dispatch_monotonic_s for rec in steady)
    wall_end = max(rec.end_monotonic_s for rec in steady)
    wall_seconds = max(0.0, wall_end - wall_start)

    successful = [rec for rec in steady if rec.success]
    failed = [rec for rec in steady if not rec.success]
    n_ok = len(successful)
    n_err = len(failed)
    n_timeout = sum(1 for rec in steady if rec.timed_out)

    error_counts = Counter(
        rec.error_type if rec.error_type else ("timeout" if rec.timed_out else "unknown_error")
        for rec in failed
    )

    ttft_samples = [
        rec.ttft_ms
        for rec in successful
        if rec.ttft_ms is not None and (rec.completion_tokens is None or rec.completion_tokens >= 1)
    ]
    e2e_samples = [rec.e2e_latency_ms for rec in successful if rec.e2e_latency_ms is not None]
    itl_samples = [
        rec.itl_ms
        for rec in successful
        if rec.itl_ms is not None
        and rec.completion_tokens is not None
        and rec.completion_tokens > 1
    ]

    output_tps: float | None = None
    aggregate_tps: float | None = None
    mean_per_req_output_tps: float | None = None
    mean_per_req_decode_tps: float | None = None

    if n_ok > 0:
        all_have_output = all(rec.completion_tokens is not None for rec in successful)
        all_have_input = all(rec.prompt_tokens is not None for rec in successful)

        if wall_seconds > 0.0 and all_have_output:
            total_output_tokens = sum(
                rec.completion_tokens for rec in successful if rec.completion_tokens is not None
            )
            output_tps = total_output_tokens / wall_seconds

            if all_have_input:
                total_input_tokens = sum(
                    rec.prompt_tokens for rec in successful if rec.prompt_tokens is not None
                )
                aggregate_tps = (total_input_tokens + total_output_tokens) / wall_seconds

        per_req_rates: list[float] = []
        decode_rates: list[float] = []
        for rec in successful:
            if (
                rec.completion_tokens is not None
                and rec.e2e_latency_ms is not None
                and rec.e2e_latency_ms > 0.0
            ):
                per_req_rates.append(rec.completion_tokens / (rec.e2e_latency_ms / 1000.0))
            if (
                rec.completion_tokens is not None
                and rec.completion_tokens > 1
                and rec.first_token_monotonic_s is not None
                and rec.end_monotonic_s > rec.first_token_monotonic_s
            ):
                decode_rates.append(
                    (rec.completion_tokens - 1)
                    / (rec.end_monotonic_s - rec.first_token_monotonic_s)
                )

        if per_req_rates:
            mean_per_req_output_tps = sum(per_req_rates) / len(per_req_rates)
        if decode_rates:
            mean_per_req_decode_tps = sum(decode_rates) / len(decode_rates)

    successful_rps = (n_ok / wall_seconds) if wall_seconds > 0.0 else None
    attempted_rps = (total_requests / wall_seconds) if wall_seconds > 0.0 else None
    error_rate_percent = (n_err / total_requests) * 100.0
    timeout_rate_percent = (n_timeout / total_requests) * 100.0

    return BenchmarkSummary(
        total_requests=total_requests,
        successful_requests=n_ok,
        failed_requests=n_err,
        timeout_requests=n_timeout,
        error_breakdown=dict(sorted(error_counts.items())),
        steady_state_wall_seconds=wall_seconds,
        ttft=compute_latency_distribution(ttft_samples),
        e2e_latency=compute_latency_distribution(e2e_samples),
        itl=compute_latency_distribution(itl_samples),
        output_tokens_per_second=output_tps,
        mean_per_request_output_tps=mean_per_req_output_tps,
        mean_per_request_decode_tps=mean_per_req_decode_tps,
        aggregate_throughput_tokens_per_second=aggregate_tps,
        successful_rps=successful_rps,
        attempted_rps=attempted_rps,
        error_rate_percent=error_rate_percent,
        timeout_rate_percent=timeout_rate_percent,
    )
