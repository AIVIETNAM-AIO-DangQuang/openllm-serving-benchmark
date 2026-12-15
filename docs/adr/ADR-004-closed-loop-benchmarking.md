# ADR-004: Closed-Loop Locust Load Driver + Pure-Python R-7 Metrics Engine

- **Status**: Accepted
- **Date**: 2026-12-14

## Context

LLM benchmarking requires strict separation of cold-start model load, warm-up, and steady-state phases, exact TTFT/ITL/token throughput calculations, and exact R-7 linear-interpolated percentiles. Locust's built-in aggregated statistics round percentiles and do not natively compute LLM token metrics or exclude warm-up phases.

## Decision

Use headless **Locust 2.x** (`wait_time=constant(0)`) draining a pre-populated `gevent.queue.Queue` of `N_total` deterministic prompts at fixed concurrency `C` (**closed-loop** model) after an explicit warm-up phase completes. Delegate all 9 metric formulas, R-7 percentiles, JSON raw+summary persistence, and Markdown/CSV comparison reports to standalone pure-Python modules (`src/benchmark/metrics.py`, `src/benchmark/compare.py`).

## Consequences & Trade-offs

- **Pros**: Reproducible concurrency sweeps (`C = 1, 2, 4, 8`), exact request counts with zero overshoot, mathematically verifiable `< 10^-6` unit tests, and full raw audit trails.
- **Cons**: Closed-loop load generation exhibits **coordinated omission** under saturation compared to open-loop Poisson arrival rates; every generated comparison report discloses this limitation explicitly.
