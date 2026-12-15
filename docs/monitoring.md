# Monitoring & Metrics Interpretation Guide

OpenLLM Serving & Benchmark exposes Prometheus metrics from both the **API Gateway** (`api-gateway:8080/metrics`) and the **vLLM inference engine** (`vllm:8000/metrics`). Launch the optional monitoring profile with:

```bash
docker compose --profile monitoring up -d --build
```

- Prometheus UI: `http://localhost:9090` (verify both `openllm-api-gateway` and `openllm-vllm` targets are `UP`).
- Grafana UI (optional): `http://localhost:3000` (pre-wired to Prometheus with the starter `OpenLLM Serving & Benchmark Overview` dashboard).

---

## 1. API Gateway Metrics (`GET /metrics`)

| Metric Name | Type | Labels | Meaning |
|-------------|------|--------|---------|
| `gateway_requests_total` | Counter | `endpoint`, `method`, `status_code`, `stream`, `outcome` | Total inference calls (`outcome`: `success`, `error`, `timeout`, `client_disconnected`). |
| `gateway_requests_in_flight` | Gauge | `endpoint`, `stream` | Currently active inference requests; MUST return to `0` after client disconnects or completions. |
| `gateway_request_duration_seconds` | Histogram | `endpoint`, `stream` | Gateway-observed end-to-end duration in seconds. |
| `gateway_ttft_seconds` | Histogram | *(none)* | Gateway-observed Time To First Token (first non-empty `event: token`) for streaming calls. |
| `gateway_upstream_errors_total` | Counter | `error_type` | Upstream failures grouped by `timeout`, `unavailable`, `upstream_5xx`, `stream_error`. |
| `gateway_tokens_total` | Counter | `direction` | Cumulative tokens observed (`prompt` and `completion`). |
| `gateway_model_ready` | Gauge | *(none)* | Latest readiness state (`1` = ready, `0` = loading/unavailable/timeout). |

*Security guarantee*: Prompts, generated text, request IDs, and secrets are NEVER placed in Prometheus labels.

---

## 2. Native vLLM Inference & GPU KV-Cache Metrics (`vllm:8000/metrics`)

Scraped directly from vLLM on `openllm-net` without duplicating engine instrumentation in FastAPI:

| Metric Name | Signal & Bottleneck Interpretation |
|-------------|------------------------------------|
| `vllm:num_requests_running` | Sequences actively batched on the GPU. Compare against `VLLM_MAX_NUM_SEQS`. |
| `vllm:num_requests_waiting` | Requests queued waiting for KV cache or batch slots; sustained `> 0` signals saturation and rising TTFT. |
| `vllm:kv_cache_usage_perc` / `vllm:gpu_cache_usage_perc` | Fraction of allocated GPU KV-cache blocks occupied. Approaching `1.0` triggers preemptions on 6 GB GPUs. |
| `vllm:num_preemptions_total` | Sequences evicted/recomputed due to KV-cache exhaustion — reduce concurrency or `VLLM_MAX_MODEL_LEN`. |
| `vllm:time_to_first_token_seconds` | Engine-side prefill + queue TTFT (subtract from `gateway_ttft_seconds` to isolate gateway + network overhead). |
| `vllm:time_per_output_token_seconds` | Engine-side decode latency per output token (ITL/TPOT). |

---

## 3. Useful PromQL Queries

- **Successful RPS (1m window)**:
  ```promql
  sum(rate(gateway_requests_total{outcome="success"}[1m]))
  ```
- **Error Ratio (%)**:
  ```promql
  100 * sum(rate(gateway_requests_total{outcome!="success"}[5m])) / clamp_min(sum(rate(gateway_requests_total[5m])), 1e-9)
  ```
- **Gateway TTFT P95 (ms)**:
  ```promql
  1000 * histogram_quantile(0.95, sum by (le) (rate(gateway_ttft_seconds_bucket[5m])))
  ```
- **Output Token Throughput (tokens/s)**:
  ```promql
  rate(gateway_tokens_total{direction="completion"}[1m])
  ```
