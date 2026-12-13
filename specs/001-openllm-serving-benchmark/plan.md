# Implementation Plan: OpenLLM Serving & Benchmark

**Branch**: `001-openllm-serving-benchmark` | **Date**: 2026-12-14 | **Spec**: [spec.md](./spec.md)  
**Input**: Feature specification from `specs/001-openllm-serving-benchmark/spec.md` and confirmed target GPU hardware (**NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM, Ampere SM 8.6**).

---

## Summary

**OpenLLM Serving & Benchmark** is a modular, production-oriented, single-node LLMOps platform that separates an asynchronous **FastAPI API Gateway** from a dedicated **vLLM** inference server inside Docker Compose over an internal Docker network. External clients consume a clean custom REST & Server-Sent Events (SSE) contract (`/v1/generate`, `/v1/generate/stream`, `/model`, `/health`, `/ready`, `/metrics`), while the Gateway delegates inference, tokenization, Qwen2.5 ChatML formatting, continuous batching, and KV-cache management to vLLM's native OpenAI-compatible HTTP server (`POST /v1/chat/completions` with `stream_options={"include_usage": true}`). Reproducible closed-loop concurrency benchmarking is driven by headless **Locust 2.x** paired with a pure-Python deterministic metrics/reporting engine (`JSON` raw+summary, `Markdown` & `CSV` comparison reports), and observability is powered by **Prometheus** (scraping both Gateway and vLLM native metrics) with optional **Grafana** under a Docker Compose profile.

---

## Technical Context

**Language/Version**: Python `3.11` (`python:3.11-slim` for API Gateway & Benchmark Runner; matches dev host `Python 3.11.9`)

**Primary Dependencies**:
- Serving Gateway: `fastapi`, `uvicorn[standard]`, `pydantic`, `pydantic-settings`, `httpx`, `structlog`, `prometheus-client` (all pinned)
- Inference Engine: Official `vllm/vllm-openai` Docker image (pinned release tag, e.g., `vllm/vllm-openai:v0.7.3`)
- Benchmarking: `locust` (2.x headless), `pyyaml`, `httpx`, pure-Python R-7 metrics & Markdown/CSV reporter
- Testing & Quality: `pytest`, `pytest-asyncio`, `respx`, `ruff`, `mypy`
- Monitoring: `prom/prometheus` (pinned), optional `grafana/grafana` (pinned) under Compose `--profile monitoring`

**Storage**: File-based only (Docker named volume `hf_cache` for HuggingFace model weights; versioned YAML benchmark configs in `benchmarks/configs/`; immutable JSON raw+summary run files in `benchmarks/results/`; Markdown/CSV reports in `benchmarks/reports/`). No database required.

**Testing**: `pytest` (unit tests, FastAPI + mocked vLLM integration tests via `respx`, SSE streaming + early disconnect + mid-stream error tests, deterministic benchmark math tests with `< 10^-6` tolerance). All automated unit/integration tests run on CPU-only/non-compatible-GPU dev hosts (including the user's Quadro P2000 dev machine).

**Target Platform**:
- **Serving & Benchmark Execution Host (Verified)**: Single-node host with **NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM, Ampere SM 8.6)**, Docker Engine + Docker Compose v2 + NVIDIA Container Toolkit.
- **Local Development Host (Verified)**: Windows workstation (`Quadro P2000 5 GB SM 6.1`, `Python 3.11.9`, `Docker 29.8.2`) — used strictly for coding, linting, type-checking, and mocked `pytest` suites (official vLLM does NOT support Pascal SM 6.1).

**Default Model & Validated Serving Configuration (RTX 3060 Laptop 6 GB)**:
- Model: `Qwen/Qwen2.5-1.5B-Instruct` (~1.54B params, GQA `2` KV heads, `28` layers, `~3.08 GB` weights in `bfloat16`, `~28 KB/token` KV cache).
- Validated vLLM flags: `--dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.85 --max-num-seqs 16` (`~5.1 GB` budget → `~1.0 GB` KV cache ≈ `~38,000` tokens; safely fits `C = 1, 2, 4, 8, 16` short/medium prompts).
- Low-VRAM Contingency (if laptop OS/display occupies > 1 GB VRAM): `--enforce-eager` or `Qwen/Qwen2.5-1.5B-Instruct-AWQ` (`--quantization awq_marlin`, `~1.1 GB` weights on SM 8.6). See [research.md](./research.md#1-hardware-compatibility--modelserving-validation) for full math.

**Project Type**: Modular single-repository Python web-service + CLI benchmark toolkit + Docker Compose stack.

**Performance Goals**: Accurate, reproducible measurement of all 9 benchmark metrics (TTFT, E2E latency, ITL, Output TPS, Aggregate Throughput, Successful/Attempted RPS, Error Rate, Timeout Rate, R-7 P50/P90/P95/P99) across closed-loop concurrency sweeps (`C = 1, 2, 4, 8`, optional `16`) with `< 10^-6` metric calculation error and zero orphaned streams on early client disconnect.

**Constraints**: Single-node GPU-only fail-fast (no silent CPU fallback); no Kubernetes, no multi-node distributed serving, no multi-model routing, no auth/billing, no fine-tuning, no RAG, no custom Web UI dashboard, no multi-tenancy.

**Scale/Scope**: Personal production-grade LLMOps portfolio MVP serving 1 open-source model on 1 GPU (6 GB VRAM) with 1–16 concurrent requests.

---

## Constitution Check

*GATE: Evaluated Pre-Design (before Phase 0) and Re-checked Post-Design (after Phase 1 artifacts).*

| Principle | Pre-Design Status | Post-Design Status | Verification Evidence |
|-----------|-------------------|--------------------|-----------------------|
| **I. Modular Architecture** | PASS | PASS | Clean package separation (`config`, `gateway`, `inference`, `monitoring`, `benchmark`); business logic decoupled from vLLM via `InferenceClient` protocol; single repo, only 2 core containers (`api-gateway` + `vllm`). |
| **II. Reliability** | PASS | PASS | Strict Pydantic v2 validation (`422`), explicit connect/read/total timeouts (`504`), graceful upstream error mapping (`502`/`503`), isolated `/health` vs `/ready`, zero silent exception swallowing. |
| **III. Performance Engineering** | PASS | PASS | Exact separation of `model_load` → `warmup` → `steady_state`; all 9 metrics + R-7 percentiles; full hardware/model/serving/workload metadata captured in JSON and Markdown/CSV reports. |
| **IV. Reproducibility** | PASS | PASS | Pinned Python dependencies & Docker image tags (`vllm/vllm-openai:v0.7.3`, `prom/prometheus:v2.55.1`), versioned YAML benchmark configs, persistent `hf_cache`, raw JSON + metadata saved per run. |
| **V. Testing** | PASS | PASS | Unit tests, FastAPI + `respx`-mocked vLLM integration tests (success, failure, timeout, `503` loading), SSE streaming + disconnect + mid-stream error tests, deterministic R-7 math verification tests. |
| **VI. Security** | PASS | PASS | Zero hardcoded secrets; env vars + `.env.example`; strict prompt size & generation bounds; sanitized `ErrorResponse` envelope never leaks stack traces or secrets. |
| **VII. Code Quality** | PASS | PASS | Python 3.11 full type hints (`mypy`), PEP 8 (`ruff`), JSON `structlog` with `request_id`, small focused modules, ADRs captured in `research.md`. |
| **VIII. Scope Control** | PASS | PASS | Strictly single-node Docker Compose MVP; all 8 Out of Scope items excluded; Prometheus/Grafana optional via `--profile monitoring` without over-engineering core serving. |
| **IX. Documentation** | PASS | PASS | Dedicated `quickstart.md`, `contracts/api-contract.md`, `contracts/benchmark-schema.md`, plus mandatory methodology & known limitations in README and every generated report. |

**Gate Result**: **PASS** (0 violations; no Complexity Tracking overrides required).

---

## 1. Architecture Overview & Component Responsibilities

### 1.1 High-Level Architecture

```mermaid
flowchart LR
    Client["Client / Developer\n(HTTP & SSE)"] --> GW["API Gateway\n(FastAPI + Uvicorn)\n:8080"]
    Bench["Benchmark Runner\n(Locust Headless + Metrics Engine)"] --> GW
    GW -- "Internal Docker Network\nPOST /v1/chat/completions\nGET /health, /v1/models" --> VLLM["Inference Server\n(vLLM OpenAI Server)\nGPU: RTX 3060 6GB\n:8000 (internal)"]
    VLLM --- Cache[("Named Volume\nhf_cache")]
    Prom["Prometheus\n(Profile: monitoring)\n:9090"] -- "Scrape /metrics" --> GW
    Prom -- "Scrape /metrics" --> VLLM
    Graf["Grafana (Optional)\n(Profile: monitoring)\n:3000"] --> Prom
    Bench --> Artifacts[("JSON Raw+Summary\nMarkdown & CSV Reports")]
```

### 1.2 Component Responsibilities

| Component | Module / Service | Core Responsibilities | Explicitly NOT Responsible For |
|-----------|------------------|-----------------------|--------------------------------|
| **API Gateway** | `src/gateway/` (Container: `api-gateway`) | HTTP routing (`/v1/generate`, `/v1/generate/stream`, `/model`, `/health`, `/ready`, `/metrics`), Pydantic v2 input validation, request ID propagation, SSE framing (`token`/`done`/`error`), error sanitization, client disconnect detection, gateway-level Prometheus metrics, JSON structured logging. | Loading model weights, tokenization, KV cache, GPU scheduling, chat template rendering. |
| **Inference Adapter** | `src/inference/` (Inside `api-gateway`) | Protocol interface `InferenceClient` + `VLLMHttpClient` implementation over `httpx.AsyncClient` calling vLLM's `/v1/chat/completions` (`stream_options.include_usage=true`), `/health`, `/v1/models`; granular timeout enforcement, upstream SSE parsing, response normalization, error translation. | HTTP route registration, benchmark math, business-level metrics aggregation. |
| **Model Serving** | Container: `vllm` (`vllm/vllm-openai`) | GPU verification (fail-fast if no NVIDIA GPU), HuggingFace model download/cache load, ChatML prompt formatting, continuous batching, PagedAttention KV-cache management, native token counting, native `/health` & Prometheus `/metrics`. | External client input-size/error-envelope policies, custom SSE event framing. |
| **Configuration** | `src/config/` | Typed Pydantic `BaseSettings` loading from environment variables with startup fail-fast validation; builds non-sensitive `ServingConfigSnapshot` for `/model` (never exposes `HF_TOKEN`). | Hardcoding secrets or model paths. |
| **Monitoring** | `src/monitoring/` + `deploy/monitoring/` | Gateway `prometheus-client` metric registry & middleware; `structlog` JSON logger config; Prometheus scrape config (`api-gateway` + `vllm`); optional Grafana provisioned datasource & starter dashboard. | Custom web dashboard UI development. |
| **Benchmarking** | `src/benchmark/` + `benchmarks/` | YAML config loader/validator; pre-flight `/ready` + `/model` check; hardware metadata prober + override merger; warm-up phase; closed-loop headless Locust 2.x load driver with exact request-budget queue; SSE TTFT/ITL timestamp recorder; pure-Python R-7 metrics engine; JSON exporter; Markdown & CSV comparison reporter. | Running inside the `api-gateway` server process. |

---

## 2. Request & Streaming Sequence Diagrams

### 2.1 Synchronous Text Generation (`POST /v1/generate`)

```mermaid
sequenceDiagram
    participant C as Client
    participant GW as API Gateway (FastAPI)
    participant AD as VLLMHttpClient Adapter
    participant V as vLLM Server (GPU)

    C->>GW: POST /v1/generate (prompt, params)
    GW->>GW: Assign X-Request-ID & validate GenerateRequest
    alt Validation fails
        GW-->>C: 422 ErrorResponse (VALIDATION_ERROR)
    else Valid request
        GW->>AD: generate(request, request_id)
        AD->>V: POST /v1/chat/completions (stream=false)
        alt Success
            V-->>AD: 200 JSON (content, finish_reason, usage)
            AD-->>GW: Normalized GenerateResult
            GW->>GW: Update metrics & structured log
            GW-->>C: 200 GenerateResponse
        else Timeout
            AD--xV: Cancel request after UPSTREAM_TIMEOUT_SECONDS
            AD-->>GW: Raise UpstreamTimeoutError
            GW-->>C: 504 ErrorResponse (UPSTREAM_TIMEOUT)
        else Upstream down / loading
            V-->>AD: Connection error or 503
            AD-->>GW: Raise ModelNotReadyError / UpstreamUnavailableError
            GW-->>C: 503 / 502 ErrorResponse (sanitized)
        end
    end
```

### 2.2 End-to-End Streaming (`POST /v1/generate/stream`), Early Disconnect & Mid-Stream Error

```mermaid
sequenceDiagram
    participant C as Client / Benchmark Runner
    participant GW as API Gateway (FastAPI)
    participant AD as VLLMHttpClient Adapter
    participant V as vLLM Server (GPU)

    C->>GW: POST /v1/generate/stream (prompt, params)
    GW->>GW: Validate GenerateRequest (pre-stream 422 if invalid)
    GW->>AD: open_stream(request, request_id)
    AD->>V: POST /v1/chat/completions (stream=true, include_usage=true)
    alt Upstream unavailable before headers
        AD-->>GW: Pre-stream UpstreamUnavailableError / Timeout
        GW-->>C: 502 / 503 / 504 JSON ErrorResponse
    else Upstream 200 stream opened
        GW-->>C: HTTP 200 text/event-stream (X-Accel-Buffering: no)
        loop For each upstream SSE chunk
            V-->>AD: data: {"choices":[{"delta":{"content":"..."}}]}
            AD-->>GW: TokenChunk(delta)
            GW-->>C: event: token / data: {"request_id":...,"index":k,"delta":"..."}
        end
        alt Normal completion
            V-->>AD: data: {"choices":[],"usage":{"prompt_tokens":I,"completion_tokens":O,...}}
            V-->>AD: data: [DONE]
            AD-->>GW: StreamDone(finish_reason, usage)
            GW-->>C: event: done / data: {"model":...,"finish_reason":...,"usage":...,"latency_ms":...}
        else Client disconnects early
            C--xGW: TCP close / disconnect detected
            GW->>AD: Exit async generator -> close httpx stream (finally)
            AD--xV: Close upstream TCP socket -> vLLM aborts GPU sequence
            GW->>GW: Decrement in_flight gauge & log client_disconnected
        else Mid-stream upstream error or read timeout
            V--xAD: Stream error / timeout
            AD-->>GW: Raise StreamUpstreamError
            GW-->>C: event: error / data: {"error_code":...,"message":...,"request_id":...}
            GW->>GW: Close stream, increment error counter & log
        end
    end
```

### 2.3 Benchmark Execution Flow (Warm-up → Closed-Loop Steady-State → Export)

```mermaid
sequenceDiagram
    participant Op as Operator
    participant BR as Benchmark Runner (CLI)
    participant LOC as Locust Headless (C Users)
    participant GW as API Gateway
    participant FS as Results & Reports

    Op->>BR: Run scenario YAML (C, N_warmup, N_total, stream)
    BR->>BR: Validate YAML & probe local GPU/CPU/RAM (or apply override)
    BR->>GW: GET /ready & GET /model
    GW-->>BR: 200 Ready + ModelProfile & ServingConfigSnapshot
    BR->>GW: Execute N_warmup requests (phase="warmup") & await all completion
    BR->>LOC: Start headless Locust (users=C, spawn_rate=C, wait=0, Queue(N_total))
    loop Closed-loop until Queue empty & all in-flight complete
        LOC->>GW: POST /v1/generate/stream (or /v1/generate)
        GW-->>LOC: SSE token(t_first)...done(t_end, usage) or error/timeout
        LOC->>BR: Append RawRequestRecord(phase="steady_state")
    end
    LOC->>BR: runner.quit() cleanly
    BR->>BR: Compute 9 metrics & R-7 percentiles on steady_state only
    BR->>FS: Write <run_id>_<scenario>.json (metadata + summary + raw_records)
```

---

## 3. Project Directory Structure

### Documentation (this feature)

```text
specs/001-openllm-serving-benchmark/
├── spec.md                     # Approved feature specification + clarifications
├── plan.md                     # This implementation plan
├── research.md                 # Hardware validation, stack compatibility & ADRs
├── data-model.md               # Domain entities, Pydantic constraints & state machines
├── quickstart.md               # Reproducible setup, run & validation guide
├── checklists/
│   └── requirements.md         # Spec quality checklist (16/16 passing)
└── contracts/
    ├── api-contract.md         # HTTP/SSE API & internal vLLM adapter contract
    ├── openapi.yaml            # OpenAPI 3.1 gateway contract
    └── benchmark-schema.md     # Benchmark YAML, JSON artifact & MD/CSV report schemas
```

### Source Code (repository root)

```text
openllm-serving-benchmark/
├── .env.example                # Documented env vars & RTX 3060 6GB safe defaults (no secrets)
├── .gitignore
├── pyproject.toml              # Project metadata, ruff, mypy, pytest configuration
├── requirements.txt            # Pinned runtime dependencies (API Gateway)
├── requirements-bench.txt      # Pinned benchmark dependencies (Locust, PyYAML, etc.)
├── requirements-dev.txt        # Pinned test & lint dependencies (pytest, respx, ruff, mypy)
├── Dockerfile                  # Multi-stage slim Python 3.11 image for API Gateway
├── docker-compose.yml          # Core serving stack (vllm + api-gateway) + monitoring profile
├── README.md                   # Architecture, setup, API usage, benchmarking, troubleshooting, limitations
├── docs/
│   ├── adr/                    # Concise Architecture Decision Records (ADR-001..006)
│   ├── deployment.md           # Deployment, operations & 6 GB laptop GPU troubleshooting guide
│   ├── gpu-compatibility.md    # GPU compatibility limits & VRAM budgets (RTX 3060 6GB vs SM 6.1)
│   └── monitoring.md           # Gateway + vLLM Prometheus metric reference & PromQL guide
├── scripts/
│   ├── verify_vllm.py          # Live vLLM readiness & basic sync inference smoke check
│   ├── smoke_stream.py         # Live SSE streaming & early disconnect verification
│   └── verify_compose.py       # Docker Compose cold-start & graceful shutdown verifier
├── deploy/
│   └── monitoring/
│       ├── prometheus.yml      # Scrapes api-gateway:8080/metrics & vllm:8000/metrics
│       └── grafana/
│           ├── provisioning/   # Auto-provisioned Prometheus datasource & dashboard provider
│           └── dashboards/     # Starter JSON dashboard (Gateway + vLLM KV cache/TTFT)
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py         # Pydantic BaseSettings (fail-fast) + ServingConfigSnapshot builder
│   ├── gateway/
│   │   ├── __init__.py
│   │   ├── app.py              # FastAPI app factory, lifespan (httpx client), exception handlers
│   │   ├── schemas.py          # GenerateRequest/Response, SSE events, ErrorResponse, Model/Health schemas
│   │   ├── middleware.py       # Request ID correlation, latency timing, structured access logs
│   │   ├── streaming.py        # SSE formatter (token/done/error) + disconnect-safe generator
│   │   └── routes/
│   │       ├── __init__.py
│   │       ├── generate.py     # POST /v1/generate, POST /v1/generate/stream
│   │       ├── model.py        # GET /model
│   │       └── health.py       # GET /health, GET /ready, GET /metrics
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── base.py             # InferenceClient Protocol + domain exceptions & normalized DTOs
│   │   ├── vllm_args.py        # vLLM GPU-only CLI flag builder from Settings
│   │   └── vllm_client.py      # VLLMHttpClient calling vLLM OpenAI API + SSE parser + readiness probe
│   ├── monitoring/
│   │   ├── __init__.py
│   │   ├── logging.py          # structlog JSON setup & secret-safe field filtering
│   │   └── metrics.py          # Prometheus counters, gauges, histograms
│   └── benchmark/
│       ├── __init__.py
│       ├── config.py           # BenchmarkConfig Pydantic schema + YAML loader
│       ├── metadata.py         # /model fetcher + nvidia-smi/OS/CPU/RAM probe + override merge
│       ├── sse_client.py       # Client SSE parser recording exact t_req, t_first, t_end, usage
│       ├── locust_driver.py    # Headless Locust closed-loop driver with bounded Queue(N_total)
│       ├── metrics.py          # Pure-Python 9 benchmark metrics + R-7 linear interpolation percentiles
│       ├── runner.py           # CLI entrypoint: pre-flight -> warm-up -> Locust steady-state -> JSON export
│       └── compare.py          # CLI entrypoint: multi-run comparison -> Markdown + CSV reports
├── benchmarks/
│   ├── configs/                # Version-controlled benchmark YAML scenarios (c1, c2, c4, c8, non-stream)
│   ├── results/                # .gitkeep (raw + summary JSON artifacts)
│   └── reports/                # .gitkeep (generated Markdown + CSV comparison reports)
└── tests/
    ├── conftest.py             # Shared fixtures, mock settings, TestClient / AsyncClient factories
    ├── unit/
    │   ├── test_settings.py
    │   ├── test_vllm_args.py
    │   ├── test_vllm_client.py
    │   ├── test_schemas.py
    │   ├── test_sse_formatting.py
    │   ├── test_docker_config.py
    │   ├── test_benchmark_metrics.py   # Exact R-7 & all 9 metrics + edge cases (N_ok=0, O_i<=1, non-stream)
    │   └── test_benchmark_compare.py   # Markdown/CSV rendering + environment mismatch warnings
    └── integration/
        ├── test_health_and_model.py    # /health=200 vs /ready=503/200, /model
        ├── test_generate_sync.py       # Success, 422 validation, 502/503 unavailable, 504 timeout
        ├── test_generate_stream.py     # SSE token/done sequence, early client disconnect, mid-stream error
        ├── test_metrics.py             # Prometheus /metrics exposition, counters, TTFT, in_flight=0
        └── test_benchmark_runner.py    # Mocked warm-up -> closed-loop Locust -> JSON export E2E
```

**Structure Decision**: Single-project modular Python package under `src/` with cleanly separated subpackages (`config`, `gateway`, `inference`, `monitoring`, `benchmark`) matching Constitution Principle I. No multi-repo split or extra microservices.

---

## 4. API Contracts & Data Flow

Full contracts are documented in:
- [contracts/api-contract.md](./contracts/api-contract.md) (External endpoints, SSE wire frames, error table, internal vLLM mapping)
- [contracts/openapi.yaml](./contracts/openapi.yaml) (OpenAPI 3.1 machine-readable specification)
- [contracts/benchmark-schema.md](./contracts/benchmark-schema.md) (YAML config, JSON raw+summary artifact, Markdown & CSV report schemas)
- [data-model.md](./data-model.md) (All entity schemas, validation rules, and state machines)

### End-to-End Data Flow Summary

1. **Synchronous Inference**: Client JSON → FastAPI `GenerateRequest` validation → `VLLMHttpClient` maps `prompt` to `messages=[{"role":"user","content":prompt}]` → `vllm:8000/v1/chat/completions` (`stream=false`) → normalized `GenerateResponse` + Prometheus counter/histogram update + `structlog` JSON entry.
2. **Streaming Inference**: Client JSON → FastAPI pre-stream validation → `VLLMHttpClient` opens `httpx` stream to `vllm:8000/v1/chat/completions` (`stream=true`, `stream_options={"include_usage": true}`) → each non-empty `delta.content` is immediately yielded as `event: token` (zero response buffering, first chunk records `gateway_ttft_seconds`) → final usage/finish chunk emits `event: done` → `finally` guarantees `httpx` stream closure & `in_flight` decrement even on early client disconnect.
3. **Monitoring Flow**: `api-gateway` updates in-process Prometheus metrics per request; `vllm` exposes engine/KV-cache metrics natively on `:8000/metrics`; Prometheus scrapes both targets on the internal Docker network; optional Grafana queries Prometheus.
4. **Benchmarking Flow**: `runner.py` loads versioned YAML → checks `GET /ready` & fetches `GET /model` → collects hardware metadata (local probe + optional override) → runs `N_warmup` requests sequentially/concurrently until drained → launches headless Locust (`C` closed-loop users draining `Queue(N_total)`) → records monotonic `RawRequestRecord` per request → computes 9 steady-state metrics → writes JSON → `compare.py` aggregates multiple JSON files into Markdown + CSV reports.

---

## 5. Configuration Design

All runtime parameters are configured via environment variables (`.env` locally, never committed) with a fully documented `.env.example`:

| Group | Variables | Default (Validated for RTX 3060 6 GB) | Validation / Security |
|-------|-----------|---------------------------------------|-----------------------|
| **Model & vLLM** | `MODEL_NAME`, `MODEL_REVISION`, `VLLM_IMAGE`, `VLLM_DTYPE`, `VLLM_QUANTIZATION`, `VLLM_MAX_MODEL_LEN`, `VLLM_GPU_MEMORY_UTILIZATION`, `VLLM_MAX_NUM_SEQS`, `VLLM_ENFORCE_EAGER` | `Qwen/Qwen2.5-1.5B-Instruct`, `main`, `vllm/vllm-openai:v0.7.3`, `bfloat16`, *(empty)*, `4096`, `0.85`, `16`, `false` | `VLLM_GPU_MEMORY_UTILIZATION` in `(0.1, 0.98]`; `VLLM_MAX_MODEL_LEN >= 256`; exposed safely in `/model` `serving_config`. |
| **Secrets** | `HF_TOKEN` | *(empty — optional for public Qwen2.5)* | Passed only to `vllm` container env; **never** logged, serialized in `/model`, or returned in errors. |
| **Gateway Service** | `GATEWAY_HOST`, `GATEWAY_PORT`, `VLLM_BASE_URL`, `GPU_DEVICE_NAME`, `UPSTREAM_CONNECT_TIMEOUT_SECONDS`, `UPSTREAM_REQUEST_TIMEOUT_SECONDS`, `READINESS_TIMEOUT_SECONDS`, `LOG_LEVEL` | `0.0.0.0`, `8080`, `http://vllm:8000`, *(empty — optional label)*, `5.0`, `60.0`, `3.0`, `INFO` | Strict positive float checks; fail-fast on startup if invalid; `GPU_DEVICE_NAME` is an optional non-sensitive display label for `/model` (`null` if unset). |
| **Input Guardrails** | `MAX_PROMPT_CHARS`, `DEFAULT_MAX_TOKENS`, `MAX_GENERATION_TOKENS` | `8192`, `256`, `1024` | `DEFAULT_MAX_TOKENS <= MAX_GENERATION_TOKENS <= VLLM_MAX_MODEL_LEN`. |

---

## 6. Error Handling Strategy

- **No Silent Exception Swallowing**: Every boundary catches explicit exception classes (`pydantic.ValidationError`, `httpx.TimeoutException`, `httpx.ConnectError`, `httpx.HTTPStatusError`, `asyncio.CancelledError`) and maps them to typed domain exceptions (`ModelNotReadyError`, `UpstreamUnavailableError`, `UpstreamTimeoutError`, `UpstreamProtocolError`) plus a global fallback handler (`500 INTERNAL_ERROR`) that logs full exception context internally via `structlog`.
- **Timeout Granularity**:
  - Readiness probe (`/ready`): short `3.0s` timeout so health probes never stall.
  - Sync generation (`/v1/generate`): `connect=5.0s`, `read=UPSTREAM_REQUEST_TIMEOUT_SECONDS` (`60.0s`), enforced overall deadline.
  - Streaming generation (`/v1/generate/stream`): `connect=5.0s`, per-chunk read timeout (`UPSTREAM_REQUEST_TIMEOUT_SECONDS`) + overall stream deadline so stalled generation cannot hold connections open indefinitely.
- **Pre-Stream vs Mid-Stream Error Rule**:
  - Failure *before* upstream returns HTTP `200` → standard HTTP `422`/`502`/`503`/`504` with JSON `ErrorResponse`.
  - Failure *after* SSE headers are flushed → emit `event: error` with sanitized `ErrorResponse` JSON and close stream cleanly.
- **Sanitization**: Upstream raw error bodies, internal container hostnames, Python tracebacks, and environment secrets are **never** forwarded to clients; clients receive only `error_code`, safe `message`, and `request_id`.
- **Resource Cleanup on Disconnect**: Streaming generator wraps upstream `httpx.AsyncClient.stream(...)` in `try ... finally` and monitors `request.is_disconnected()`, guaranteeing upstream socket closure and `gateway_requests_in_flight` decrement on disconnect or cancellation.

---

## 7. Testing Strategy

All automated tests run via `pytest` with **zero GPU dependency** (executable directly on the user's Windows Quadro P2000 dev machine and in standard CPU CI):

| Layer | Target Modules | Technique & Verification Focus |
|-------|----------------|--------------------------------|
| **Unit Tests** (`tests/unit/`) | `settings.py`, `schemas.py`, `streaming.py`, `benchmark/metrics.py`, `benchmark/compare.py` | Fail-fast invalid env configs; prompt/param boundary checks (`prompt=""`, `max_tokens=0`, extra fields, `top_p=0`); SSE event serialization; **deterministic benchmark math verification** for all 9 metrics & R-7 percentiles (`< 10^-6` error), edge cases ($N_{\text{ok}}=0$, $O_i=0$, $O_i=1$, missing `prompt_tokens`, non-streaming TTFT/ITL = `N/A`, warm-up exclusion); Markdown/CSV output & hardware mismatch warnings. |
| **Integration Tests — Sync & Health** (`tests/integration/`) | FastAPI app + `VLLMHttpClient` mocked via `respx` | `/health=200` while `/ready=503` (vLLM down/loading/timeout); `/ready=200` when vLLM `/health` & `/v1/models` succeed; `/model` snapshot omits `HF_TOKEN`; `/v1/generate` success + `usage`, `422` validation rejection (upstream not called), `502`/`503` upstream failure, `504` timeout; `/metrics` counter increments. |
| **Integration Tests — Streaming** (`tests/integration/test_generate_stream.py`) | `POST /v1/generate/stream` + mocked upstream SSE | Incremental `event: token` chunks → `event: done` with `usage`; pre-stream `422` and `503`; mid-stream upstream error/timeout emitting `event: error` without leaking internals; **client early disconnect test** proving upstream `httpx` stream is closed and `gateway_requests_in_flight` returns to `0`. |
| **Live Smoke & Benchmark Verification** (on RTX 3060 6 GB host) | Full Docker Compose stack | Documented in [quickstart.md](./quickstart.md): cold-start `/health` vs `/ready`, live sync & SSE streaming, disconnect check, Prometheus scrape check, and concurrency sweep `C = 1, 2, 4, 8`. |
| **Static Quality Gates** | Entire `src/` and `tests/` | `ruff check` + `ruff format --check` (PEP 8) and `mypy src` (strict Python 3.11 type hints). |

---

## 8. Benchmarking Engineering Methodology

1. **Three-Phase Execution Isolation**:
   - **Cold Start / Model Load ($T_{\text{load}}$)**: Measured separately from gateway boot until first `GET /ready = 200` **only when** the initial probe observed `loading`/`not_ready` before transitioning to `ready` (if upstream vLLM was already ready on first probe, e.g., after a gateway restart, `model_load_time_seconds` is `null` to prevent reporting misleading sub-second load times); never included in request latency.
   - **Warm-up Phase ($N_{\text{warmup}}$)**: Default `max(concurrency, 4)` requests executed and completely drained before steady-state begins (warms CUDA kernels, allocator pools, and HTTP connection pools). Raw records are saved with `phase="warmup"` for auditability and strictly excluded from summary metrics.
   - **Steady-State Phase ($N_{\text{total}}$)**: Bounded request queue (`e.g., 40` requests per run, configurable per YAML) dispatched over `C` concurrent closed-loop Locust users; `T_wall` spans `min(t_req)` to `max(t_end)` of steady-state records only.
2. **Closed-Loop vs Open-Loop Strategy (MVP Choice)**:
   - **Closed-loop (selected for MVP)**: Fixed `C` concurrent users (`wait_time=constant(0)`) pulling from a bounded queue of `N_total` prompts. Guarantees repeatable GPU batch pressure across concurrency sweeps (`C = 1, 2, 4, 8`, optional `16` on RTX 3060 6 GB) without client queue blowup.
   - **Open-loop (explicitly deferred post-MVP)**: Constant/Poisson arrival rate $\lambda$ RPS. Every generated Markdown report transparently notes the closed-loop **coordinated omission** caveat so reviewers understand latency results reflect fixed-concurrency saturation rather than unbounded open arrival rates.
3. **Workload Control (Prompt & Output Length)**:
   - Versioned YAML configs specify deterministic prompt lists (short ~64–128 tokens, medium ~256–512 tokens) and fixed generation parameters (`temperature: 0.0`, `max_tokens: 128` or `256`) so output length variance does not confound cross-run comparisons.
4. **Measurement Boundaries & All 9 Metrics**:
   - **TTFT**: `t_first - t_req` at arrival of first non-empty SSE `event: token` (streaming only; `N/A` for non-streaming or $O_i=0$). Includes gateway + local loopback/LAN transport overhead (explicitly documented as client-observed TTFT).
   - **End-to-End Latency**: `t_end - t_req` on successful requests only ($N_{\text{ok}}$).
   - **ITL**: `(t_end - t_first) / (O_i - 1)` on streaming requests with $O_i > 1$ (`N/A` otherwise).
   - **Output TPS**: System $\sum O_i / T_{\text{wall}}$ + per-request mean rates.
   - **Aggregate Throughput**: $\sum (I_i + O_i) / T_{\text{wall}}$ (`N/A` if $I_i$ unavailable).
   - **RPS**: Reports both **Successful RPS** ($N_{\text{ok}} / T_{\text{wall}}$) and **Attempted RPS** ($N_{\text{total}} / T_{\text{wall}}$).
   - **Error Rate & Timeout Rate**: $N_{\text{err}} / N_{\text{total}} \times 100\%$ (with error-type breakdown) and $N_{\text{timeout}} / N_{\text{total}} \times 100\%$ (subset of $N_{\text{err}}$). Failed/timed-out requests are excluded from latency percentiles so fixed timeout ceilings do not distort P95/P99.
   - **Latency Percentiles (P50, P90, P95, P99)**: Standard R-7 linear interpolation on sorted successful samples (`N/A` if $N_{\text{ok}} = 0$).

---

## 9. Docker Deployment Design

### 9.1 `Dockerfile` (API Gateway)
- Base image: `python:3.11-slim` (multi-stage or clean wheel install with `--no-cache-dir`).
- Non-root user (`appuser`) for container security hygiene.
- Installs pinned `requirements.txt`, copies `src/`, exposes port `8080`.
- Runs `uvicorn src.gateway.app:create_app --factory --host 0.0.0.0 --port 8080 --workers 1` (single async worker avoids redundant metric registries and is strictly I/O-bound).
- Built-in container `HEALTHCHECK` probing `GET http://localhost:8080/health`.

### 9.2 `docker-compose.yml` Topology

| Service | Image / Build | Profile | Ports | Network & Volumes | Healthcheck & Resource Rules |
|---------|---------------|---------|-------|-------------------|------------------------------|
| **`vllm`** | `${VLLM_IMAGE:-vllm/vllm-openai:v0.7.3}` | *(default)* | Internal `8000` only (not published by default) | `openllm-net`; volume `hf_cache:/root/.cache/huggingface`; `ipc: host` | NVIDIA GPU reservation (`driver: nvidia`, `count: 1`, `capabilities: [gpu]`); fail-fast if GPU unavailable; `healthcheck` on `http://localhost:8000/health` with `start_period: 120s`. |
| **`api-gateway`** | `build: .` | *(default)* | `${GATEWAY_PORT:-8080}:8080` | `openllm-net` | `depends_on: vllm` (`condition: service_started` — NOT `service_healthy`, so Gateway starts immediately and demonstrates `/health=200` vs `/ready=503` while the model loads!); `healthcheck` on `/health`; `mem_limit: 512m`. |
| **`prometheus`** | `prom/prometheus:v2.55.1` | `monitoring` | `9090:9090` | `openllm-net`; mounts `deploy/monitoring/prometheus.yml` | Scrapes `api-gateway:8080/metrics` & `vllm:8000/metrics` every `5s`. |
| **`grafana`** | `grafana/grafana:11.3.1` | `monitoring` | `3000:3000` | `openllm-net`; mounts provisioned datasource & dashboard | Optional visual monitoring; credentials configurable via `.env`. |

*Design highlight*: Using `depends_on: vllm: condition: service_started` is an intentional reliability design choice — it lets operators observe live cold-start behavior (`GET /health → 200`, `GET /ready → 503 loading`, then `GET /ready → 200 ready`) rather than blocking API Gateway boot behind a 2-minute model download.

---

## 10. Key Technical Decisions & Trade-offs Summary

Full rationale and rejected alternatives are recorded in [research.md](./research.md#3-key-technical-decisions--trade-offs-adrs):

1. **Two-container separation (FastAPI ↔ vLLM)** vs in-process vLLM: Prevents duplicate model loads across workers, isolates API health from GPU OOM/crashes, and keeps API builds lightweight and testable without GPU.
2. **External custom REST/SSE API + Internal vLLM OpenAI-compatible `/v1/chat/completions` adapter**: Gives clean external guardrails/error envelopes while reusing vLLM's ChatML template, PagedAttention, continuous batching, and `stream_options.include_usage=true` without duplicating engine logic.
3. **RTX 3060 Laptop 6 GB VRAM budgeting (`bfloat16`, `max_model_len=4096`, `gpu_memory_utilization=0.85`)**: Leaves ~0.9 GB safety margin for laptop OS/display while providing ~38K KV cache tokens for concurrency sweeps; documents `--enforce-eager` and `Qwen2.5-1.5B-Instruct-AWQ` as verified contingencies.
4. **Locust headless closed-loop driver + pure-Python R-7 metrics engine**: Combines industry-standard concurrent virtual-user execution with mathematically exact LLM metrics (`TTFT`, `ITL`, `Aggregate TPS`, R-7 percentiles) and clean warm-up exclusion.
5. **Prometheus + optional Grafana under `--profile monitoring`**: Delivers full application + vLLM inference/KV-cache observability without bloating minimal core MVP deployments.

---

## Complexity Tracking

> No Constitution violations exist. Table intentionally left empty.

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| *(None)* | — | — |
