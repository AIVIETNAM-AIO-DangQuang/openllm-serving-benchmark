# Benchmark Comparison Report: rtx3060-concurrency-sweep

**Generated (UTC)**: `2026-12-15T10:43:20.314992+00:00`  
**Runs Compared**: `4`

## 1. Run Metadata & Hardware Context

| Run ID | Scenario | Model | GPU (VRAM MiB) | Dtype | Max Len | GPU Util | Mode |
|--------|----------|-------|----------------|-------|---------|----------|------|
| `20261215T104010Z-9bdc37` | `rtx3060-c1-stream` | `Qwen/Qwen2.5-1.5B-Instruct` | NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB) | `bfloat16` | 4096 | 0.85 | SSE stream |
| `20261215T104045Z-4fd852` | `rtx3060-c2-stream` | `Qwen/Qwen2.5-1.5B-Instruct` | NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB) | `bfloat16` | 4096 | 0.85 | SSE stream |
| `20261215T104111Z-0e1cbe` | `rtx3060-c4-stream` | `Qwen/Qwen2.5-1.5B-Instruct` | NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB) | `bfloat16` | 4096 | 0.85 | SSE stream |
| `20261215T104132Z-ff7b1b` | `rtx3060-c8-stream` | `Qwen/Qwen2.5-1.5B-Instruct` | NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB) | `bfloat16` | 4096 | 0.85 | SSE stream |

## 2. Environment Mismatch Warnings

- No hardware, model, serving-config, or generation-parameter mismatches.

## 3. Steady-State Performance Comparison

| Scenario | C | N_ok / N | TTFT P50 / P95 / P99 (ms) | E2E P50 / P95 / P99 (ms) | ITL P50 / P95 (ms) | Out TPS | Agg TPS | Succ / Att RPS | Err % | Timeout % |
|----------|---|----------|---------------------------|--------------------------|--------------------|---------|---------|----------------|-------|-----------|
| `rtx3060-c1-stream` | 1 | 20/20 | 29.01 / 31.08 / 37.44 | 1562.77 / 1622.19 / 1624.16 | 12.11 / 12.57 | 81.02 | 116.09 | 0.750 / 0.750 | 0.00% | 0.00% |
| `rtx3060-c2-stream` | 2 | 24/24 | 29.45 / 47.07 / 205.01 | 1711.29 / 1757.28 / 1759.27 | 13.25 / 13.58 | 142.37 | 204.00 | 1.318 / 1.318 | 0.00% | 0.00% |
| `rtx3060-c4-stream` | 4 | 32/32 | 34.69 / 396.69 / 645.15 | 1778.93 / 1910.21 / 2170.84 | 13.71 / 13.94 | 261.09 | 374.11 | 2.417 / 2.417 | 0.00% | 0.00% |
| `rtx3060-c8-stream` | 8 | 40/40 | 57.44 / 1169.36 / 1476.20 | 1896.59 / 2806.65 / 3141.33 | 14.57 / 14.77 | 417.08 | 597.16 | 3.852 / 3.852 | 0.00% | 0.00% |

## 4. Warm-up vs Steady-State Separation

| Scenario | Model Load Time (s) | Warm-up Requests | Warm-up Duration (s) | Steady-State Requests | Steady-State Wall (s) |
|----------|---------------------|------------------|----------------------|-----------------------|-----------------------|
| `rtx3060-c1-stream` | N/A | 4 | 5.67 | 20 | 26.66 |
| `rtx3060-c2-stream` | N/A | 4 | 5.51 | 24 | 18.21 |
| `rtx3060-c4-stream` | N/A | 4 | 5.54 | 32 | 13.24 |
| `rtx3060-c8-stream` | N/A | 8 | 10.94 | 40 | 10.38 |

## 5. Methodology & Known Limitations

All metrics are computed strictly on the steady-state phase, excluding model load time and all warm-up requests. Workload generation follows a closed-loop fixed-concurrency (C) model driven by headless Locust virtual users draining a bounded deterministic prompt queue. Latency percentiles (P50, P90, P95, P99) use standard R-7 linear interpolation over successful requests only (failed and timed-out requests are tracked via Error Rate and Timeout Rate). TTFT is client-observed arrival of the first non-empty SSE `event: token` chunk; ITL is `(t_end - t_first) / (O_i - 1)` for streaming responses with `O_i > 1`; non-streaming TTFT/ITL and unavailable metrics are explicitly reported as `N/A`.

**Known Limitations**:

- Closed-loop workload limitation (coordinated omission): virtual users dispatch the next request only after the previous request finishes or times out; under constant open-loop external arrival rates, queueing tail latency (P95/P99) can be higher.
- Client-observed TTFT and E2E latency include local loopback/LAN transport and FastAPI gateway forwarding overhead in addition to raw vLLM GPU compute time.
- Single-node laptop/workstation GPUs (e.g., RTX 3060 Laptop 6 GB) may experience thermal throttling or shared OS/display VRAM contention across long sweeps.
- Token counts depend on upstream vLLM reporting (`stream_options.include_usage=true`); when unavailable, throughput fields are reported as `N/A` rather than estimated silently.
