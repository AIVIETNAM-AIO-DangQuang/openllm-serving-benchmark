# Data Model: OpenLLM Serving & Benchmark

**Feature**: `001-openllm-serving-benchmark`  
**Date**: 2026-12-14  
**Scope**: Domain entities, Pydantic schema definitions (types, bounds, validation rules), and lifecycle state transitions for Inference API, Model Profile, Health/Readiness, Operational Metrics, Benchmark Execution, and Comparison Reports.

---

## 1. Inference API Entities

### 1.1 `GenerateRequest`

Incoming payload for both `POST /v1/generate` (synchronous) and `POST /v1/generate/stream` (SSE streaming).

| Field | Type | Required | Default | Validation Constraints |
|-------|------|----------|---------|------------------------|
| `prompt` | `str` | Yes | — | Must be non-empty after stripping leading/trailing whitespace (`len(prompt.strip()) >= 1`); `len(prompt) <= MAX_PROMPT_CHARS` (configurable via env, default `8192`). |
| `max_tokens` | `int` | No | `DEFAULT_MAX_TOKENS` (`256`) | `1 <= max_tokens <= MAX_GENERATION_TOKENS` (configurable via env, default `1024`, must not exceed `VLLM_MAX_MODEL_LEN`). |
| `temperature` | `float` | No | `0.7` | `0.0 <= temperature <= 2.0`. |
| `top_p` | `float` | No | `0.9` | `0.0 < top_p <= 1.0`. |
| `stop` | `list[str] \| None` | No | `None` | If provided: `1 <= len(stop) <= 4`; each stop sequence non-empty and `len(seq) <= 64`. |

*Validation Rule*: Unknown extra fields are rejected (`extra="forbid"`) to prevent silent parameter typos (e.g., `max_token` instead of `max_tokens`).

### 1.2 `TokenUsage`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `prompt_tokens` | `int \| None` | Yes | Prompt token count reported by vLLM (`>= 0`), or `null` if unavailable. |
| `completion_tokens` | `int \| None` | Yes | Generated output token count reported by vLLM (`>= 0`), or `null` if unavailable. |
| `total_tokens` | `int \| None` | Yes | Total tokens (`prompt_tokens + completion_tokens`), or `null` if either component is unavailable. |

### 1.3 `GenerateResponse` (Synchronous `POST /v1/generate`)

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `request_id` | `str` | Yes | Unique correlation ID (UUIDv4 or forwarded sanitized `X-Request-ID`). |
| `model` | `str` | Yes | Served model identifier (e.g., `Qwen/Qwen2.5-1.5B-Instruct`). |
| `generated_text` | `str` | Yes | Complete generated output text. |
| `finish_reason` | `Literal["stop", "length", "unknown"]` | Yes | Termination reason normalized from upstream backend. |
| `usage` | `TokenUsage` | Yes | Token usage statistics (explicit `null` fields if backend omits them). |
| `latency_ms` | `float` | Yes | Gateway-measured end-to-end processing duration in milliseconds (`>= 0`). |

### 1.4 Streaming SSE Event Payloads (`POST /v1/generate/stream`)

All events are transmitted as `Content-Type: text/event-stream` with explicit named events:

1. **`event: token`** (`SSETokenEvent`):
   - `request_id: str` — Correlation ID.
   - `index: int` — Zero-based incremental chunk sequence number (`>= 0`).
   - `delta: str` — Incremental text content fragment (may be 1+ tokens).
2. **`event: done`** (`SSEDoneEvent`):
   - `request_id: str` — Correlation ID.
   - `model: str` — Served model identifier.
   - `finish_reason: Literal["stop", "length", "unknown"]` — Normalized termination reason.
   - `usage: TokenUsage` — Token usage from vLLM (`stream_options.include_usage=true`); explicit `null` fields if unavailable.
   - `latency_ms: float` — Gateway-measured total stream duration in milliseconds.
3. **`event: error`** (`SSEErrorEvent`):
   - Same structure as `ErrorResponse` below; emitted if an upstream failure or timeout occurs *after* HTTP `200 text/event-stream` headers were already flushed, immediately followed by controlled stream termination.

### 1.5 `FieldValidationError` & `ErrorResponse` (Unified Error Envelope)

**`FieldValidationError`**:

| Field | Type | Required | Constraints |
|-------|------|----------|-------------|
| `field` | `str` | Yes | Non-empty dotted field path of the violating input parameter (e.g., `prompt`, `max_tokens`). |
| `reason` | `str` | Yes | Non-empty safe validation failure message (no raw secrets or tracebacks). |

**`ErrorResponse`** — used for all HTTP 4xx/5xx error responses and SSE `event: error` frames. Never includes stack traces, internal URLs, host paths, or secrets.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `error_code` | `str` | Yes | Machine-readable error code (`VALIDATION_ERROR`, `MODEL_NOT_READY`, `UPSTREAM_UNAVAILABLE`, `UPSTREAM_TIMEOUT`, `UPSTREAM_ERROR`, `STREAM_INTERRUPTED`, `INTERNAL_ERROR`). |
| `message` | `str` | Yes | Safe, human-readable summary of the error. |
| `request_id` | `str` | Yes | Correlation ID matching structured server logs. |
| `details` | `list[FieldValidationError] \| None` | No | Populated only for `VALIDATION_ERROR`. |

---

## 2. Model Profile & Health Entities

### 2.1 `ServingConfigSnapshot` (Non-Sensitive Serving Configuration)

| Field | Type | Description |
|-------|------|-------------|
| `engine` | `str` | Inference engine identifier (e.g., `vllm`). |
| `dtype` | `str` | Configured model dtype (e.g., `bfloat16`). |
| `quantization` | `str \| None` | Quantization method if configured (e.g., `awq_marlin`), else `null`. |
| `max_model_len` | `int` | Configured maximum context length (e.g., `4096`). |
| `gpu_memory_utilization` | `float` | Configured vLLM GPU memory fraction (e.g., `0.85`). |
| `max_num_seqs` | `int` | Configured maximum concurrent sequences (e.g., `16`). |
| `max_prompt_chars` | `int` | Gateway input character limit. |
| `max_generation_tokens` | `int` | Gateway output token limit. |
| `upstream_timeout_seconds` | `float` | Configured inference request timeout. |

### 2.2 `ModelProfileResponse` (`GET /model`)

| Field | Type | Description |
|-------|------|-------------|
| `model_id` | `str` | Configured model ID (e.g., `Qwen/Qwen2.5-1.5B-Instruct`). |
| `model_revision` | `str \| None` | Pinned HuggingFace revision/commit/tag if configured. |
| `status` | `Literal["loading", "ready", "unavailable"]` | Current live serving state derived from upstream check. |
| `model_load_time_seconds` | `float \| None` | Measured elapsed time from gateway boot until first successful readiness probe **only when** the initial probe observed `loading`/`not_ready` before transitioning to `ready`; `null` if not yet ready or if upstream was already ready on first probe (e.g., after gateway restart). |
| `gpu_device` | `str \| None` | Optional GPU device label populated from `GPU_DEVICE_NAME` env var (e.g., `NVIDIA GeForce RTX 3060 Laptop GPU`), else `null` (live hardware probing is performed by the benchmark runner on the host via `nvidia-smi` or `hardware_override`). |
| `serving_config` | `ServingConfigSnapshot` | Non-sensitive serving parameters for benchmark reproducibility. |

### 2.3 `HealthResponse` (`GET /health`) & `ReadinessResponse` (`GET /ready`)

- **`HealthResponse`** (always HTTP `200` while FastAPI process is alive):
  - `status: Literal["ok"]`
  - `service: str` (`"openllm-api-gateway"`)
  - `timestamp: datetime` (ISO-8601 UTC)
- **`ReadinessResponse`** (HTTP `200` when upstream vLLM & target model are verified ready; HTTP `503` otherwise):
  - `status: Literal["ready", "not_ready"]`
  - `model_id: str`
  - `upstream_status: Literal["healthy", "loading", "unavailable", "timeout"]`
  - `reason: str \| None` (safe diagnostic reason when `not_ready`)
  - `timestamp: datetime` (ISO-8601 UTC)

---

## 3. Benchmark & Reproducibility Entities

### 3.1 `BenchmarkConfig` (Versioned YAML Configuration)

| Field | Type | Constraints | Description |
|-------|------|-------------|-------------|
| `scenario_name` | `str` | Non-empty slug | Unique human-readable name for the scenario (e.g., `qwen25-1.5b-c4-stream`). |
| `target_base_url` | `str` | Valid HTTP(S) URL | API Gateway base URL (e.g., `http://localhost:8080`). |
| `workload_mode` | `Literal["closed_loop"]` | Fixed to `"closed_loop"` in MVP | Explicitly records closed-loop workload model. |
| `concurrency` | `int` | `>= 1` | Fixed number of concurrent Locust virtual users (`C`). |
| `warmup_requests` | `int` | `>= 0` | Number of warm-up requests drained before steady-state begins. |
| `total_requests` | `int` | `>= 1` | Exact number of steady-state requests (`N_total`). |
| `stream` | `bool` | `true` or `false` | Uses `/v1/generate/stream` if `true`, else `/v1/generate`. |
| `prompts` | `list[str]` | `len >= 1`, non-empty strings | Deterministic prompt set cycled across queued requests (or loaded from a versioned prompt file). |
| `generation_params` | `dict` | Valid `max_tokens`, `temperature`, `top_p`, `stop` | Shared generation parameters sent with every request. |
| `request_timeout_seconds` | `float` | `> 0` | Client-side per-request timeout threshold. |
| `hardware_override` | `HardwareMetadata \| None` | Optional | Explicit hardware metadata override when running benchmark remotely from a non-GPU client host. |
| `output_dir` | `str` | Valid path | Directory where JSON run artifacts are written. |

### 3.2 `HardwareMetadata` & `ExperimentMetadata`

- **`HardwareMetadata`**:
  - `gpu_name: str \| None` (probed via `nvidia-smi` or overridden)
  - `gpu_vram_mib: int \| None`
  - `gpu_driver_version: str \| None`
  - `cpu_model: str \| None`
  - `cpu_cores: int \| None`
  - `system_ram_gb: float \| None`
  - `os_info: str`
  - `metadata_source: Literal["auto_local", "api_and_local", "config_override", "partial"]`
- **`ExperimentMetadata`**:
  - `run_id: str` (UTC timestamp + short UUID)
  - `started_at_utc: datetime`
  - `completed_at_utc: datetime`
  - `git_commit: str \| None`
  - `model_profile: ModelProfileResponse` (fetched live from `GET /model`)
  - `hardware: HardwareMetadata`
  - `benchmark_config: BenchmarkConfig`
  - `model_load_time_seconds: float \| None`
  - `warmup_duration_seconds: float`
  - `steady_state_wall_seconds: float` ($T_{\text{wall}}$)

### 3.3 `RawRequestRecord`

One record per executed request (both warm-up and steady-state, tagged via `phase`).

| Field | Type | Description |
|-------|------|-------------|
| `request_index` | `int` | Zero-based index within its phase. |
| `phase` | `Literal["warmup", "steady_state"]` | Guarantees warm-up records are never mixed into steady-state stats. |
| `request_id` | `str \| None` | Gateway correlation ID if returned. |
| `prompt_chars` | `int` | Character length of prompt sent. |
| `dispatch_monotonic_s` | `float` | `time.perf_counter()` at request dispatch ($t_{\text{req}, i}$). |
| `first_token_monotonic_s` | `float \| None` | `time.perf_counter()` at first non-empty `event: token` ($t_{\text{first}, i}$); `null` if non-streaming or $O_i = 0$ or failed. |
| `end_monotonic_s` | `float` | `time.perf_counter()` at `event: done`, full response, error, or timeout ($t_{\text{end}, i}$). |
| `success` | `bool` | `true` only for valid completed responses (`event: done` or HTTP `200`). |
| `timed_out` | `bool` | `true` if terminated by client timeout or gateway `504` / SSE timeout error. |
| `http_status` | `int \| None` | HTTP status code if received. |
| `error_type` | `str \| None` | Categorized failure (`timeout`, `upstream_unavailable`, `validation_error`, `stream_error`, `connection_error`, `invalid_response`). |
| `error_message` | `str \| None` | Sanitized failure summary. |
| `prompt_tokens` | `int \| None` | Input token count ($I_i$) from server. |
| `completion_tokens` | `int \| None` | Output token count ($O_i$) from server. |
| `ttft_ms` | `float \| None` | Computed $\text{TTFT}_i$ in ms (`null` if non-streaming / $O_i = 0$ / failed). |
| `e2e_latency_ms` | `float \| None` | Computed $L_i$ in ms (`null` if failed). |
| `itl_ms` | `float \| None` | Computed $\text{ITL}_i$ in ms/token (`null` if non-streaming / $O_i \le 1$ / failed). |

### 3.4 `LatencyDistribution` & `BenchmarkSummary`

- **`LatencyDistribution`**: `count: int`, `mean_ms: float | None`, `min_ms: float | None`, `max_ms: float | None`, `p50_ms: float | None`, `p90_ms: float | None`, `p95_ms: float | None`, `p99_ms: float | None` (computed via R-7 linear interpolation; all numeric fields `null` when `count == 0`).
- **`BenchmarkSummary`** (computed strictly from `phase == "steady_state"` records):
  - `total_requests: int` ($N_{\text{total}}$)
  - `successful_requests: int` ($N_{\text{ok}}$)
  - `failed_requests: int` ($N_{\text{err}}$)
  - `timeout_requests: int` ($N_{\text{timeout}}$)
  - `error_breakdown: dict[str, int]`
  - `steady_state_wall_seconds: float` ($T_{\text{wall}}$)
  - `ttft: LatencyDistribution`
  - `e2e_latency: LatencyDistribution`
  - `itl: LatencyDistribution`
  - `output_tokens_per_second: float | None` (system-level $\sum O_i / T_{\text{wall}}$)
  - `mean_per_request_output_tps: float | None`
  - `mean_per_request_decode_tps: float | None`
  - `aggregate_throughput_tokens_per_second: float | None` ($\sum (I_i + O_i) / T_{\text{wall}}$, `null` if any $I_i$ unavailable)
  - `successful_rps: float | None` ($N_{\text{ok}} / T_{\text{wall}}$)
  - `attempted_rps: float | None` ($N_{\text{total}} / T_{\text{wall}}$)
  - `error_rate_percent: float` ($N_{\text{err}} / N_{\text{total}} \times 100$)
  - `timeout_rate_percent: float` ($N_{\text{timeout}} / N_{\text{total}} \times 100$)

### 3.5 `ComparisonReport`

Structured aggregation across two or more `BenchmarkRun` JSON artifacts, exported as Markdown (`.md`) and CSV (`.csv`).

| Field | Type | Constraints | Description |
|-------|------|-------------|-------------|
| `report_name` | `str` | Non-empty slug | Output filename stem for `.md` and `.csv`. |
| `generated_at_utc` | `datetime` | ISO-8601 UTC | Report creation timestamp. |
| `runs` | `list[BenchmarkRunRow]` | `len >= 1` | Ordered summary rows combining metadata and steady-state metrics per run (null metrics rendered as `N/A`). |
| `mismatch_warnings` | `list[str]` | `>= 0` items | Explicit warnings whenever `model_id`, `gpu_name`, `dtype`, `max_model_len`, `stream`, or `generation_params` differ across compared runs. |
| `methodology_notes` | `str` | Non-empty | Documents closed-loop workload model, coordinated-omission caveat, R-7 percentile formula, and warm-up exclusion. |
| `limitations` | `list[str]` | `len >= 1` | Explicit known limitations (closed-loop model, single-node laptop/server GPU caveats, network loopback overhead). |

---

## 4. Lifecycle State Transitions

### 4.1 Model Serving & Readiness State Machine

```mermaid
stateDiagram-v2
    [*] --> Starting: Container boot (GPU check)
    Starting --> Failed: Missing GPU / Invalid Config / OOM (Fail-fast)
    Starting --> LoadingModel: GPU verified (SM >= 7.5)
    LoadingModel --> Failed: Model download/load error or VRAM OOM
    LoadingModel --> Ready: vLLM /health = 200 & model registered
    Ready --> Unavailable: vLLM crash / OOM / network disconnect
    Unavailable --> Ready: vLLM recovered & readiness check passes
    Failed --> [*]: Container exits non-zero (gateway /ready = 503)
```

### 4.2 Streaming Inference Request Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Validating: POST /v1/generate/stream
    Validating --> Rejected: Invalid schema/bounds (HTTP 422)
    Validating --> CheckingUpstream: Valid request
    CheckingUpstream --> PreStreamError: Upstream down/timeout (HTTP 502/503/504)
    CheckingUpstream --> Streaming: Upstream 200 stream opened (flush SSE headers)
    Streaming --> Streaming: Emit event: token (index 0..k)
    Streaming --> Completed: Upstream finish + usage -> emit event: done
    Streaming --> ClientDisconnected: Client closes socket -> cancel upstream stream
    Streaming --> MidStreamError: Upstream error/timeout -> emit event: error
    Rejected --> [*]
    PreStreamError --> [*]
    Completed --> [*]
    ClientDisconnected --> [*]
    MidStreamError --> [*]
```
