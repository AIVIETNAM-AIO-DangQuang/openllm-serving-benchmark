# API & Internal Adapter Contract: OpenLLM Serving & Benchmark

**Feature**: `001-openllm-serving-benchmark`  
**Date**: 2026-12-14  
**Base URL (Default)**: `http://localhost:8080`

---

## 1. External API Endpoints Summary

| Method | Path | Purpose | Success Code | Error Codes |
|--------|------|---------|--------------|-------------|
| `POST` | `/v1/generate` | Synchronous text generation | `200 OK` | `400`, `422`, `502`, `503`, `504`, `500` |
| `POST` | `/v1/generate/stream` | Streaming text generation (SSE) | `200 OK` (`text/event-stream`) | `400`, `422`, `502`, `503`, `504`, `500` (pre-stream) or SSE `event: error` (mid-stream) |
| `GET` | `/model` | Model profile & non-sensitive serving config | `200 OK` | `500` |
| `GET` | `/health` | API Gateway process liveness check | `200 OK` | — |
| `GET` | `/ready` | Inference backend & model readiness check | `200 OK` | `503 Service Unavailable` |
| `GET` | `/metrics` | Prometheus text exposition metrics | `200 OK` (`text/plain; version=0.0.4`) | — |

**Common Request Header (Optional)**:
- `X-Request-ID`: Optional client correlation ID (sanitized alphanumeric/hyphen/underscore, max 64 chars); if omitted, Gateway generates a UUIDv4 and returns it in the `X-Request-ID` response header and JSON payload.

---

## 2. Endpoint Contracts

### 2.1 `POST /v1/generate` (Synchronous Text Generation)

**Request (`application/json`)**:
```json
{
  "prompt": "Explain PagedAttention in two concise sentences.",
  "max_tokens": 128,
  "temperature": 0.7,
  "top_p": 0.9,
  "stop": ["\n\n"]
}
```

**Response (`200 OK`, `application/json`)**:
```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "generated_text": "PagedAttention manages LLM key-value cache memory in non-contiguous blocks...",
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 18,
    "completion_tokens": 34,
    "total_tokens": 52
  },
  "latency_ms": 412.63
}
```

---

### 2.2 `POST /v1/generate/stream` (Streaming Text Generation via SSE)

**Request (`application/json`)**: Identical schema to `POST /v1/generate`.

**Response Headers (`200 OK`)**:
```http
Content-Type: text/event-stream; charset=utf-8
Cache-Control: no-cache
Connection: keep-alive
X-Accel-Buffering: no
X-Request-ID: 550e8400-e29b-41d4-a716-446655440000
```

**Wire Format — Normal Completion**:
```text
event: token
data: {"request_id":"550e8400-e29b-41d4-a716-446655440000","index":0,"delta":"Paged"}

event: token
data: {"request_id":"550e8400-e29b-41d4-a716-446655440000","index":1,"delta":"Attention manages..."}

event: done
data: {"request_id":"550e8400-e29b-41d4-a716-446655440000","model":"Qwen/Qwen2.5-1.5B-Instruct","finish_reason":"stop","usage":{"prompt_tokens":18,"completion_tokens":34,"total_tokens":52},"latency_ms":408.15}

```

**Wire Format — Mid-Stream Error / Timeout** (after HTTP `200` headers are already sent):
```text
event: token
data: {"request_id":"550e8400-e29b-41d4-a716-446655440000","index":0,"delta":"Paged"}

event: error
data: {"error_code":"UPSTREAM_TIMEOUT","message":"Inference backend timed out during streaming generation.","request_id":"550e8400-e29b-41d4-a716-446655440000","details":null}

```

**Streaming Guarantees**:
- First non-empty `event: token` marks the TTFT boundary.
- Pre-stream validation errors (`422`) and pre-stream upstream connection failures (`502`/`503`/`504`) return standard JSON `ErrorResponse` *before* opening the SSE stream.
- On client disconnect, Gateway exits the async generator, closes the upstream `httpx` stream context manager immediately (sending TCP FIN/RST to vLLM so GPU sequence generation aborts), decrements `gateway_requests_in_flight`, and logs `client_disconnected`.

---

### 2.3 `GET /model`

**Response (`200 OK`, `application/json`)**:
```json
{
  "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
  "model_revision": "main",
  "status": "ready",
  "model_load_time_seconds": 28.4,
  "gpu_device": "NVIDIA GeForce RTX 3060 Laptop GPU",
  "serving_config": {
    "engine": "vllm",
    "dtype": "bfloat16",
    "quantization": null,
    "max_model_len": 4096,
    "gpu_memory_utilization": 0.85,
    "max_num_seqs": 16,
    "max_prompt_chars": 8192,
    "max_generation_tokens": 1024,
    "upstream_timeout_seconds": 60.0
  }
}
```

*Notes*:
- `gpu_device` is populated from the optional `GPU_DEVICE_NAME` environment variable (defaults to `null` when unset, because `api-gateway` runs without GPU passthrough; live hardware specs are collected on the host by the benchmark runner).
- `model_load_time_seconds` is recorded only on cold-start transitions (`loading`/`not_ready` → `ready`); if vLLM was already ready on the gateway's first readiness probe (e.g., after a gateway restart), it is `null`.

---

### 2.4 `GET /health` vs `GET /ready`

**`GET /health` (`200 OK`)** — Liveness only (does NOT call vLLM):
```json
{
  "status": "ok",
  "service": "openllm-api-gateway",
  "timestamp": "2026-12-14T03:30:00Z"
}
```

**`GET /ready` (`200 OK`)** — Verified upstream vLLM health + model registered:
```json
{
  "status": "ready",
  "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
  "upstream_status": "healthy",
  "reason": null,
  "timestamp": "2026-12-14T03:30:00Z"
}
```

**`GET /ready` (`503 Service Unavailable`)** — While model is loading, crashed, or unreachable:
```json
{
  "status": "not_ready",
  "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
  "upstream_status": "loading",
  "reason": "Inference server is not yet ready to accept generation requests.",
  "timestamp": "2026-12-14T03:30:00Z"
}
```

---

### 2.5 `GET /metrics` (Prometheus Exposition Format)

Exposed Prometheus metrics from `api-gateway`:
- `gateway_requests_total{endpoint, method, status_code, stream, outcome}` (Counter)
- `gateway_requests_in_flight{endpoint, stream}` (Gauge)
- `gateway_request_duration_seconds{endpoint, stream}` (Histogram)
- `gateway_ttft_seconds` (Histogram — recorded on streaming requests with ≥ 1 token)
- `gateway_upstream_errors_total{error_type}` (Counter — `timeout`, `unavailable`, `upstream_5xx`, `stream_error`)
- `gateway_tokens_total{direction}` (Counter — `prompt`, `completion`)
- `gateway_model_ready` (Gauge — `1.0` when ready, `0.0` otherwise)

---

## 3. Unified Error Mapping Table

| Scenario | HTTP Status | `error_code` | Client Message Policy |
|----------|-------------|--------------|-----------------------|
| Malformed JSON request body | `400` | `VALIDATION_ERROR` | Safe message stating request body is not valid JSON. |
| Missing/empty prompt, prompt > `MAX_PROMPT_CHARS`, out-of-range params, extra fields | `422` | `VALIDATION_ERROR` | Lists violating field names and safe validation reasons in `details`. |
| Upstream vLLM loading / returning `503` | `503` | `MODEL_NOT_READY` | Safe message stating model is not ready; no raw upstream stack trace. |
| Connection refused / DNS failure / upstream closed unexpectedly | `502` | `UPSTREAM_UNAVAILABLE` | Safe message stating inference backend is unavailable. |
| Upstream connect/read/total timeout exceeded | `504` | `UPSTREAM_TIMEOUT` | Safe message stating request exceeded configured timeout. |
| Upstream returns unexpected 4xx/5xx or malformed payload | `502` | `UPSTREAM_ERROR` | Safe sanitized error; raw status/body logged internally only. |
| Mid-stream failure after HTTP `200` SSE started | `200` (SSE `event: error`) | `UPSTREAM_TIMEOUT` / `UPSTREAM_ERROR` / `STREAM_INTERRUPTED` | Emitted as `event: error` JSON frame, then stream closes. |
| Unhandled internal gateway exception | `500` | `INTERNAL_ERROR` | Generic safe message with `request_id`; full exception logged internally via `structlog`. |

---

## 4. Internal Gateway → vLLM Adapter Mapping

The Gateway calls vLLM over the private Docker network (`http://vllm:8000`) using vLLM's native OpenAI-compatible HTTP server:

| Gateway Operation | Upstream vLLM Endpoint | Internal Payload / Mapping Details |
|-------------------|------------------------|------------------------------------|
| `POST /v1/generate` | `POST /v1/chat/completions` | Maps `prompt` → `messages: [{"role": "user", "content": prompt}]`, sets `model=MODEL_NAME`, `stream=false`, forwards `max_tokens`, `temperature`, `top_p`, `stop`. Extracts `choices[0].message.content`, `finish_reason`, `usage`. |
| `POST /v1/generate/stream` | `POST /v1/chat/completions` | Same mapping with `stream=true` and `stream_options={"include_usage": true}`. Parses upstream OpenAI SSE `data: {...}` chunks, forwards non-empty `choices[0].delta.content` as `event: token`, captures final `usage` & `finish_reason`, emits `event: done`. |
| `GET /ready` | `GET /health` + `GET /v1/models` | Probes `/health` (short readiness timeout, e.g., `3s`) and verifies `MODEL_NAME` appears in `/v1/models` `data[].id`. |
| `GET /model` | Cached `/v1/models` check + Gateway `Settings` | Combines live readiness state, measured `model_load_time_seconds`, and non-sensitive serving config from `Settings`. |
| Prometheus scrape | `GET http://vllm:8000/metrics` | Scraped directly by Prometheus container (NOT proxied through FastAPI). |
