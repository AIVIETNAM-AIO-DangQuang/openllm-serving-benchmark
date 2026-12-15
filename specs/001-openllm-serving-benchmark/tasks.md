---

description: "Actionable, dependency-ordered implementation task list for OpenLLM Serving & Benchmark"
---

# Tasks: OpenLLM Serving & Benchmark

**Input**: Design documents from `/specs/001-openllm-serving-benchmark/`  
**Prerequisites**: [plan.md](./plan.md), [spec.md](./spec.md), [research.md](./research.md), [data-model.md](./data-model.md), [contracts/api-contract.md](./contracts/api-contract.md), [contracts/openapi.yaml](./contracts/openapi.yaml), [contracts/benchmark-schema.md](./contracts/benchmark-schema.md), [quickstart.md](./quickstart.md)  
**Target Hardware**: Serving & benchmarking verified for **NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM, SM 8.6)**; local coding & mocked `pytest` run on CPU/non-vLLM dev hosts (e.g., Windows Quadro P2000 SM 6.1).

## Format: `[ID] [P?] [Story?] Description`

- **`- [ ] T###`**: Sequential unique task ID in execution order.
- **`[P]`**: Safe to execute in parallel (distinct files, no dependency on incomplete tasks in the same wave).
- **`[US#]`**: Maps to user stories in [spec.md](./spec.md) (`US1`–`US7`). Phase 1 (Setup/Foundation) and Phase 8 (Final Validation & Documentation) omit story labels per workflow convention.
- Every task specifies exact file paths, explicit `Depends`, `Test`, and observable `Done` criteria.

---

## Phase 1: Nền tảng Dự án (Project Foundation — Setup & Blocking Prerequisites)

**Purpose**: Initialize Python 3.11 project layout, pin all dependencies, configure environment settings, structured JSON logging, and Pytest infrastructure.  
**⚠️ CRITICAL**: Must complete before Phase 2–7 feature tasks begin.

- [X] T001 Create modular package and directory skeleton (`src/config/`, `src/gateway/routes/`, `src/inference/`, `src/monitoring/`, `src/benchmark/`, `benchmarks/configs/`, `benchmarks/results/.gitkeep`, `benchmarks/reports/.gitkeep`, `deploy/monitoring/`, `docs/adr/`, `scripts/`, `tests/unit/`, `tests/integration/`) with `__init__.py` files and `.gitignore` (Depends: none | Test: verify directories and package imports resolve via `python -c "import src"` | Done: full repository tree matches `plan.md` §3 and `git status` ignores `.venv/`, `.env`, `__pycache__/`)
- [X] T002 [P] Create `pyproject.toml` configuring Python 3.11 metadata, `ruff` (PEP 8 lint/format), `mypy` (strict type hints), and `pytest` (`asyncio_mode = "auto"`) in `pyproject.toml` (Depends: T001 | Test: `ruff --version`, `mypy --version`, `pytest --collect-only` parse config without warnings | Done: tool configuration accepted cleanly by `ruff`, `mypy`, and `pytest`)
- [X] T003 [P] Pin all runtime, benchmark, and dev dependencies with exact versions in `requirements.txt`, `requirements-bench.txt`, and `requirements-dev.txt` (Depends: T001 | Test: `pip install -r requirements.txt -r requirements-bench.txt -r requirements-dev.txt` succeeds in a clean Python 3.11 venv | Done: all dependencies pinned with `==` and importable in Python 3.11)
- [X] T004 [P] Create `.env.example` with RTX 3060 6 GB validated defaults (`MODEL_NAME`, `MODEL_REVISION`, `VLLM_IMAGE`, `VLLM_DTYPE`, `VLLM_QUANTIZATION`, `VLLM_MAX_MODEL_LEN`, `VLLM_GPU_MEMORY_UTILIZATION`, `VLLM_MAX_NUM_SEQS`, `VLLM_ENFORCE_EAGER`, `HF_TOKEN`, `GATEWAY_HOST`, `GATEWAY_PORT`, `VLLM_BASE_URL`, `GPU_DEVICE_NAME`, timeouts, input guardrails, `LOG_LEVEL`) and zero real secrets in `.env.example` (Depends: T001 | Test: inspect for zero secret values and verify every setting key matches `src/config/settings.py` | Done: `.env.example` documents all variables with safe defaults per `plan.md` §5)
- [X] T005 Implement typed fail-fast Pydantic `Settings` and `ServingConfigSnapshot` builder in `src/config/settings.py` citing `data-model.md` (`ServingConfigSnapshot.engine`, `ServingConfigSnapshot.dtype`, `ServingConfigSnapshot.quantization`, `ServingConfigSnapshot.max_model_len`, `ServingConfigSnapshot.gpu_memory_utilization`, `ServingConfigSnapshot.max_num_seqs`, `ServingConfigSnapshot.max_prompt_chars`, `ServingConfigSnapshot.max_generation_tokens`, `ServingConfigSnapshot.upstream_timeout_seconds`) (Depends: T002, T003, T004 | Test: run `pytest tests/unit/test_settings.py` covering defaults, bounds, fail-fast invalid env, and `HF_TOKEN` exclusion | Done: `Settings` validates all bounds on boot and omits secrets from snapshot)
- [X] T006 [P] Implement structured JSON logger setup (`structlog`) with `request_id` context binding and secret-redacting processor in `src/monitoring/logging.py` (Depends: T003 | Test: unit test verifies valid JSON log lines containing timestamp, level, component, `request_id`, and redacted secret keys | Done: zero `print()` usage; all log records serialize as structured JSON to stdout)
- [X] T007 [P] Create shared Pytest fixtures (`test_settings`, `mock_vllm_router` via `respx`, async FastAPI client factory) in `tests/conftest.py` and write settings unit tests in `tests/unit/test_settings.py` (Depends: T005, T006 | Test: `pytest tests/unit/test_settings.py -v` | Done: all settings unit tests pass on non-GPU dev host)

**Checkpoint**: Foundation ready — `ruff`, `mypy`, `pytest`, settings, and structured logging operational without GPU.

---

## Phase 2: Phục vụ Mô hình (Model Serving — US1, Priority: P1) 🎯 MVP Core

**Goal**: Configure vLLM serving for `Qwen/Qwen2.5-1.5B-Instruct` on RTX 3060 Laptop 6 GB (SM 8.6), implement the decoupled `InferenceClient` adapter for readiness verification and basic synchronous generation, and document GPU compatibility boundaries.  
**Independent Test**: Run mocked `VLLMHttpClient` unit tests on dev host (proving loading/`503`, ready/`200`, timeout, connection errors, and sync generation) and execute `scripts/verify_vllm.py` against live vLLM on the RTX 3060 6 GB host.

- [X] T008 [P] [US1] Define `InferenceClient` Protocol, normalized domain DTOs (`InferenceGenerationResult`, `InferenceStreamChunk`, `UpstreamHealthState`), and typed domain exceptions (`ModelNotReadyError`, `UpstreamUnavailableError`, `UpstreamTimeoutError`, `UpstreamProtocolError`) in `src/inference/base.py` (Depends: T005 | Test: `mypy src/inference/base.py` passes strict typing | Done: business logic decoupled from vLLM HTTP specifics via Protocol interface)
- [X] T009 [US1] Implement `VLLMHttpClient` in `src/inference/vllm_client.py` with config-driven model selection (`MODEL_NAME`), `/health` + `/v1/models` readiness probe (`READINESS_TIMEOUT_SECONDS`), cold-start-only `model_load_time_seconds` tracking (recorded only on `loading`/`not_ready` → `ready` transition; `null` if upstream was already ready on first probe), optional `GPU_DEVICE_NAME` mapping (`null` when unset), and synchronous `POST /v1/chat/completions` (`prompt` → `messages`) normalization citing `data-model.md` (`TokenUsage.prompt_tokens`, `TokenUsage.completion_tokens`, `TokenUsage.total_tokens`, `ModelProfileResponse.model_id`, `ModelProfileResponse.model_revision`, `ModelProfileResponse.status`, `ModelProfileResponse.model_load_time_seconds`, `ModelProfileResponse.gpu_device`, `ModelProfileResponse.serving_config`) (Depends: T006, T008 | Test: `pytest tests/unit/test_vllm_client.py -v` | Done: adapter normalizes vLLM responses, handles `null` usage safely, records cold-start load time accurately, and classifies `503`/timeout/connect errors cleanly)
- [X] T010 [P] [US1] Implement vLLM GPU-only fail-fast CLI flag builder (`src/inference/vllm_args.py`) translating `.env` settings (`--model`, `--revision`, `--dtype`, `--quantization`, `--max-model-len`, `--gpu-memory-utilization`, `--max-num-seqs`, `--enforce-eager`) and rejecting invalid GPU config, with unit tests in `tests/unit/test_vllm_args.py` (Depends: T004, T005 | Test: `pytest tests/unit/test_vllm_args.py -v` validates generated CLI flags for default BF16 and AWQ contingency configs | Done: vLLM command matches validated RTX 3060 6 GB flags with GPU-only fail-fast enforcement)
- [X] T011 [P] [US1] Write unit tests for `VLLMHttpClient` (ready/loading/down readiness probes, basic sync generation, `usage` parsing, timeout, and upstream 5xx translation) using `respx` in `tests/unit/test_vllm_client.py` (Depends: T007, T009 | Test: `pytest tests/unit/test_vllm_client.py -v` | Done: 100% pass across readiness, sync inference, and failure scenarios)
- [X] T012 [P] [US1] Create live vLLM readiness and basic inference smoke script in `scripts/verify_vllm.py` to verify model startup, `/health`, `/v1/models`, and a single synchronous inference call against a live vLLM server (Depends: T009 | Test: `python scripts/verify_vllm.py --help` on dev host; run live against vLLM on RTX 3060 6 GB host | Done: script exits `0` when configured model responds cleanly and exits non-zero with diagnostic error otherwise)
- [X] T013 [P] [US1] Document GPU compatibility limits, VRAM math (`Qwen2.5-1.5B-Instruct` ~3.08 GB BF16 + ~28 KB/token KV cache), RTX 3060 Laptop 6 GB SM 8.6 serving profile, `--enforce-eager`/AWQ contingencies, and Quadro P2000 SM 6.1 exclusion in `docs/gpu-compatibility.md` (Depends: T001 | Test: cross-check all figures against `research.md` §1 | Done: clear operator reference preventing unsupported GPU deployment errors)

**Checkpoint**: Model serving configuration, readiness verification, basic inference adapter, and GPU compatibility docs are complete and unit-tested.

---

## Phase 3: API Suy luận (Inference API — US2, US1, US4 core endpoints, Priority: P1) 🎯 MVP Core

**Goal**: Implement the FastAPI API Gateway with strict Pydantic v2 request/response validation, synchronous generation (`POST /v1/generate`), model profile (`GET /model`), separated liveness/readiness (`GET /health`, `GET /ready`), and unified sanitized upstream error & timeout handling.  
**Independent Test**: Run `pytest tests/unit/test_schemas.py tests/integration/test_health_and_model.py tests/integration/test_generate_sync.py` against mocked vLLM without GPU; verify 100% contract conformance with `contracts/api-contract.md` and `contracts/openapi.yaml`.

- [X] T014 [P] [US2] Implement Pydantic v2 schemas (`GenerateRequest`, `TokenUsage`, `GenerateResponse`, `SSETokenEvent`, `SSEDoneEvent`, `FieldValidationError`, `ErrorResponse`, `ModelProfileResponse`, `HealthResponse`, `ReadinessResponse`) with `extra="forbid"` in `src/gateway/schemas.py` citing `data-model.md` (`GenerateRequest.prompt`, `GenerateRequest.max_tokens`, `GenerateRequest.temperature`, `GenerateRequest.top_p`, `GenerateRequest.stop`, `GenerateResponse.request_id`, `GenerateResponse.model`, `GenerateResponse.generated_text`, `GenerateResponse.finish_reason`, `GenerateResponse.usage`, `GenerateResponse.latency_ms`, `SSETokenEvent.request_id`, `SSETokenEvent.index`, `SSETokenEvent.delta`, `SSEDoneEvent.request_id`, `SSEDoneEvent.model`, `SSEDoneEvent.finish_reason`, `SSEDoneEvent.usage`, `SSEDoneEvent.latency_ms`, `FieldValidationError.field`, `FieldValidationError.reason`, `ErrorResponse.error_code`, `ErrorResponse.message`, `ErrorResponse.request_id`, `ErrorResponse.details`, `HealthResponse.status`, `HealthResponse.service`, `HealthResponse.timestamp`, `ReadinessResponse.status`, `ReadinessResponse.model_id`, `ReadinessResponse.upstream_status`, `ReadinessResponse.reason`, `ReadinessResponse.timestamp`) (Depends: T005 | Test: `pytest tests/unit/test_schemas.py -v` | Done: all fields, bounds, and enums enforce `data-model.md` and reject extra fields)
- [X] T015 [P] [US2] Implement request correlation (`X-Request-ID` sanitization/UUIDv4 generation), duration timing, and structured JSON access logging middleware in `src/gateway/middleware.py` (Depends: T006 | Test: verified via integration tests checking `X-Request-ID` response header and log context | Done: every request gets a sanitized `request_id` bound to response headers and logs)
- [X] T016 [US2] Implement FastAPI application factory (`create_app`), async lifespan (`httpx.AsyncClient` + `VLLMHttpClient` lifecycle), and unified sanitized exception handlers (`422 VALIDATION_ERROR`, `503 MODEL_NOT_READY`, `502 UPSTREAM_UNAVAILABLE`/`UPSTREAM_ERROR`, `504 UPSTREAM_TIMEOUT`, `500 INTERNAL_ERROR`) in `src/gateway/app.py` (Depends: T009, T014, T015 | Test: integration tests confirm zero stack traces or secret leaks in any error body | Done: all domain and validation exceptions map cleanly to `ErrorResponse` per `contracts/api-contract.md` §3)
- [X] T017 [US2] Implement `POST /v1/generate` route with dynamic `MAX_PROMPT_CHARS`/`MAX_GENERATION_TOKENS` enforcement and `VLLMHttpClient` delegation in `src/gateway/routes/generate.py` (Depends: T016 | Test: `pytest tests/integration/test_generate_sync.py -v` | Done: valid requests return `200 GenerateResponse`; invalid requests return `422` without calling upstream)
- [X] T018 [P] [US1] Implement `GET /model` route returning `ModelProfileResponse` with live readiness status, `model_load_time_seconds`, and non-sensitive `ServingConfigSnapshot` in `src/gateway/routes/model.py` (Depends: T016 | Test: `pytest tests/integration/test_health_and_model.py -k model -v` | Done: returns `200 ModelProfileResponse` with zero secrets exposed)
- [X] T019 [P] [US4] Implement separated `GET /health` (liveness, always `200` without calling vLLM) and `GET /ready` (probing vLLM readiness, `200` when ready or `503` when loading/unavailable/timeout) in `src/gateway/routes/health.py` (Depends: T016 | Test: `pytest tests/integration/test_health_and_model.py -k "health or ready" -v` | Done: `/health` stays `200` while `/ready` accurately returns `503` when vLLM is loading or down)
- [X] T020 [P] [US2] Write schema validation unit tests (empty/whitespace prompt, oversized prompt, invalid `max_tokens`/`temperature`/`top_p`/`stop`, extra fields) in `tests/unit/test_schemas.py` (Depends: T014 | Test: `pytest tests/unit/test_schemas.py -v` | Done: 100% boundary cases pass)
- [X] T021 [P] [US1] Write integration tests for `/health` vs `/ready` separation (`200` vs `503` across loading/down/timeout/ready states) and `/model` secret safety in `tests/integration/test_health_and_model.py` (Depends: T018, T019 | Test: `pytest tests/integration/test_health_and_model.py -v` | Done: all liveness, readiness, and model profile assertions pass)
- [X] T022 [P] [US2] Write integration tests for `POST /v1/generate` covering happy path with token usage, `null` usage fallback, `422` validation rejection, `503` loading, `502` unavailable/5xx, `504` timeout, and zero secret/traceback leakage in `tests/integration/test_generate_sync.py` (Depends: T017 | Test: `pytest tests/integration/test_generate_sync.py -v` | Done: all sync success and error scenarios pass)

**Checkpoint**: Synchronous Inference API, model metadata, and health/readiness endpoints are fully functional and independently verified.

---

## Phase 4: Truyền phát (Streaming — US3, Priority: P1) 🎯 MVP Core

**Goal**: Deliver true end-to-end incremental SSE streaming (`event: token`, `event: done`, `event: error`) with `stream_options={"include_usage": true}`, immediate upstream cancellation on client disconnect, and mid-stream error handling.  
**Independent Test**: Run `pytest tests/unit/test_sse_formatting.py tests/integration/test_generate_stream.py` (proving incremental chunks, `done` usage payload, mid-stream `event: error`, and upstream stream closure on early disconnect), then verify live against vLLM via `scripts/smoke_stream.py`.

- [X] T023 [US3] Implement upstream OpenAI-SSE streaming method (`stream_generate`) in `src/inference/vllm_client.py` calling `POST /v1/chat/completions` with `stream=true` and `stream_options={"include_usage": true}`, yielding normalized `InferenceStreamChunk` items and final `usage`/`finish_reason`, with per-chunk and overall timeouts and guaranteed `httpx` stream cleanup in `finally` (Depends: T009 | Test: unit test streaming parser in `tests/unit/test_vllm_client.py` | Done: parses incremental `delta.content`, captures final usage chunk, and closes upstream socket on exit/cancellation)
- [X] T024 [P] [US3] Implement SSE event wire formatter (`format_sse_event` for `event: token`, `event: done`, `event: error`) and disconnect-aware async stream wrapper (`request.is_disconnected()` check + mid-stream error translation + cleanup hook) in `src/gateway/streaming.py` (Depends: T014, T015 | Test: `pytest tests/unit/test_sse_formatting.py -v` | Done: wire frames match `contracts/api-contract.md` §2.2 byte-for-byte with zero buffering)
- [X] T025 [US3] Implement `POST /v1/generate/stream` endpoint returning `StreamingResponse` (`text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`) with pre-stream `422`/`502`/`503`/`504` JSON error handling and mid-stream `event: error` emission in `src/gateway/routes/generate.py` (Depends: T017, T023, T024 | Test: `pytest tests/integration/test_generate_stream.py -v` | Done: incremental tokens stream immediately, `event: done` terminates cleanly, and client disconnect cancels upstream)
- [X] T026 [P] [US3] Write SSE formatting unit tests in `tests/unit/test_sse_formatting.py` (Depends: T024 | Test: `pytest tests/unit/test_sse_formatting.py -v` | Done: verifies `token`, `done`, and `error` SSE framing and JSON payload schemas)
- [X] T027 [P] [US3] Write streaming integration tests in `tests/integration/test_generate_stream.py` covering incremental `event: token` delivery, `event: done` with token usage, pre-stream `422`/`503` rejection, mid-stream upstream timeout/error emitting sanitized `event: error`, and early client disconnect proving upstream `httpx` stream closure (Depends: T025 | Test: `pytest tests/integration/test_generate_stream.py -v` | Done: 100% pass including early-disconnect cleanup verification)
- [X] T028 [P] [US3] Create live streaming smoke test script in `scripts/smoke_stream.py` validating incremental token arrival, TTFT observation, `event: done`, and early client abort against a running vLLM + Gateway stack (Depends: T025 | Test: `python scripts/smoke_stream.py --help` on dev host; run live on RTX 3060 6 GB host | Done: confirms live streaming and zero hanging tasks after abort)

**Checkpoint**: Full MVP serving pipeline (sync + streaming + health/readiness + model profile) is complete and verified.

---

## Phase 5: Triển khai Docker (Docker Deployment — US7, Priority: P1) 🎯 MVP Core

**Goal**: Package the API Gateway and vLLM inference server into a reproducible, single-command Docker Compose deployment with internal networking, persistent HuggingFace cache volume, GPU reservation, container healthchecks, and clean shutdown.  
**Independent Test**: Validate `Dockerfile` build and `docker compose config` locally; execute full `docker compose up -d --build` → cold-start `/health=200` & `/ready=503` → `/ready=200` → inference → `docker compose down` on the RTX 3060 6 GB host.

- [X] T029 [P] [US7] Create `.dockerignore` and slim non-root `Dockerfile` (`python:3.11-slim`, pinned `requirements.txt`, non-root `appuser`, Uvicorn `--workers 1 --factory`, built-in `HEALTHCHECK` on `/health`) at `Dockerfile` and `.dockerignore` (Depends: T003, T016 | Test: `docker build -t openllm-api-gateway:test .` succeeds cleanly | Done: lightweight gateway image builds reproducibly and passes container healthcheck)
- [X] T030 [US7] Create core `docker-compose.yml` defining internal bridge network `openllm-net`, persistent named volume `hf_cache:/root/.cache/huggingface`, `vllm` service (`vllm/vllm-openai:v0.7.3`, NVIDIA GPU reservation, `ipc: host`, `/health` healthcheck with `start_period: 120s`, no host port published by default), and `api-gateway` service (`depends_on: vllm: condition: service_started`, `mem_limit: 512m`, env-driven config) in `docker-compose.yml` (Depends: T004, T010, T029 | Test: `docker compose --env-file .env.example config` validates with zero schema errors | Done: both services wired cleanly over `openllm-net` with reproducible env configuration)
- [X] T031 [P] [US7] Write automated Docker & Compose configuration validation tests (verifying pinned image tags, `hf_cache` volume, `openllm-net` internal network, GPU reservation block, healthchecks, and zero hardcoded secrets) in `tests/unit/test_docker_config.py` (Depends: T029, T030 | Test: `pytest tests/unit/test_docker_config.py -v` | Done: static Compose/Dockerfile compliance checks pass on dev host)
- [X] T032 [US7] Create startup, cold-start readiness transition, and graceful shutdown verification script in `scripts/verify_compose.py` (verifying `/health=200`, `/ready` transition `503→200`, sync+stream smoke requests, and clean `docker compose down` exit) (Depends: T030 | Test: `python scripts/verify_compose.py --help` on dev host; run end-to-end on RTX 3060 6 GB host | Done: reproducible startup and graceful shutdown verified without orphaned containers)

**Checkpoint**: Core MVP is deployable via one `docker compose up -d` command on RTX 3060 6 GB and fully verified.

---

## Phase 6: Đo hiệu năng (Benchmarking — US5 & US6, Priority: P2/P3)

**Goal**: Implement reproducible closed-loop concurrent load testing with headless Locust 2.x, exact monotonic TTFT/E2E/ITL measurement, pure-Python 9-metric & R-7 percentile engine, JSON raw+summary export, and Markdown/CSV multi-run comparison reporting.  
**Independent Test**: Run `pytest tests/unit/test_benchmark_metrics.py tests/unit/test_benchmark_compare.py tests/integration/test_benchmark_runner.py` (proving `< 10^-6` R-7 accuracy, warm-up exclusion, `N/A` edge cases, and report generation), then run `C = 1, 4, 8` sweeps against live stack on RTX 3060 6 GB.

- [X] T033 [P] [US5] Implement `BenchmarkConfig`, `HardwareMetadata`, `ExperimentMetadata`, `RawRequestRecord`, `LatencyDistribution`, and `BenchmarkSummary` Pydantic models + YAML config loader with fail-fast validation in `src/benchmark/config.py` citing `data-model.md` (`BenchmarkConfig.scenario_name`, `BenchmarkConfig.target_base_url`, `BenchmarkConfig.workload_mode`, `BenchmarkConfig.concurrency`, `BenchmarkConfig.warmup_requests`, `BenchmarkConfig.total_requests`, `BenchmarkConfig.stream`, `BenchmarkConfig.prompts`, `BenchmarkConfig.generation_params`, `BenchmarkConfig.request_timeout_seconds`, `BenchmarkConfig.hardware_override`, `BenchmarkConfig.output_dir`, `HardwareMetadata.gpu_name`, `HardwareMetadata.gpu_vram_mib`, `HardwareMetadata.gpu_driver_version`, `HardwareMetadata.cpu_model`, `HardwareMetadata.cpu_cores`, `HardwareMetadata.system_ram_gb`, `HardwareMetadata.os_info`, `HardwareMetadata.metadata_source`, `ExperimentMetadata.run_id`, `ExperimentMetadata.started_at_utc`, `ExperimentMetadata.completed_at_utc`, `ExperimentMetadata.git_commit`, `ExperimentMetadata.model_profile`, `ExperimentMetadata.hardware`, `ExperimentMetadata.benchmark_config`, `ExperimentMetadata.model_load_time_seconds`, `ExperimentMetadata.warmup_duration_seconds`, `ExperimentMetadata.steady_state_wall_seconds`, `RawRequestRecord.request_index`, `RawRequestRecord.phase`, `RawRequestRecord.request_id`, `RawRequestRecord.prompt_chars`, `RawRequestRecord.dispatch_monotonic_s`, `RawRequestRecord.first_token_monotonic_s`, `RawRequestRecord.end_monotonic_s`, `RawRequestRecord.success`, `RawRequestRecord.timed_out`, `RawRequestRecord.http_status`, `RawRequestRecord.error_type`, `RawRequestRecord.error_message`, `RawRequestRecord.prompt_tokens`, `RawRequestRecord.completion_tokens`, `RawRequestRecord.ttft_ms`, `RawRequestRecord.e2e_latency_ms`, `RawRequestRecord.itl_ms`, `LatencyDistribution.count`, `LatencyDistribution.mean_ms`, `LatencyDistribution.min_ms`, `LatencyDistribution.max_ms`, `LatencyDistribution.p50_ms`, `LatencyDistribution.p90_ms`, `LatencyDistribution.p95_ms`, `LatencyDistribution.p99_ms`, `BenchmarkSummary.total_requests`, `BenchmarkSummary.successful_requests`, `BenchmarkSummary.failed_requests`, `BenchmarkSummary.timeout_requests`, `BenchmarkSummary.error_breakdown`, `BenchmarkSummary.steady_state_wall_seconds`, `BenchmarkSummary.ttft`, `BenchmarkSummary.e2e_latency`, `BenchmarkSummary.itl`, `BenchmarkSummary.output_tokens_per_second`, `BenchmarkSummary.mean_per_request_output_tps`, `BenchmarkSummary.mean_per_request_decode_tps`, `BenchmarkSummary.aggregate_throughput_tokens_per_second`, `BenchmarkSummary.successful_rps`, `BenchmarkSummary.attempted_rps`, `BenchmarkSummary.error_rate_percent`, `BenchmarkSummary.timeout_rate_percent`) (Depends: T003, T014 | Test: unit tests in `tests/unit/test_benchmark_metrics.py` reject `concurrency <= 0`, `total_requests <= 0`, empty prompts | Done: all benchmark schemas enforce `data-model.md` and `contracts/benchmark-schema.md`)
- [X] T034 [P] [US5] Implement pure-Python benchmark metrics & R-7 linear interpolation calculator (all 9 spec metrics, strict `phase == "steady_state"` filtering, `N/A`/`None` handling for non-streaming TTFT/ITL, $O_i \le 1$, missing $I_i$, and $N_{\text{ok}} = 0$, plus error-type breakdown) in `src/benchmark/metrics.py` (Depends: T033 | Test: `pytest tests/unit/test_benchmark_metrics.py -v` | Done: matches hand-computed reference values within `< 10^-6` across all 9 metrics and edge cases)
- [X] T035 [P] [US5] Implement hardware & serving metadata collector (`GET /model` fetch, `nvidia-smi`/OS/CPU/RAM probe, git commit capture, and `hardware_override` merge) in `src/benchmark/metadata.py` (Depends: T033 | Test: unit test with mocked `/model` and mocked `nvidia-smi` verifies auto-collect and remote override modes | Done: produces complete `ExperimentMetadata` without failing when run on non-GPU remote client)
- [X] T036 [P] [US5] Implement benchmark HTTP & SSE request client measuring exact `time.perf_counter()` timestamps (`t_req`, `t_first` on first non-empty `event: token`, `t_end` on `event: done`/response), extracting token usage, and classifying HTTP errors, SSE `event: error`, and client timeouts into `RawRequestRecord` in `src/benchmark/sse_client.py` (Depends: T033 | Test: tested via `tests/integration/test_benchmark_runner.py` with mocked sync, streaming, error, and timeout responses | Done: accurately records TTFT, E2E, ITL, usage, and error/timeout flags without crashing on failure)
- [X] T037 [US5] Implement headless Locust 2.x closed-loop load driver (`wait_time=constant(0)`, `C` users draining pre-populated `gevent.queue.Queue` of exactly `N_total` prompts, firing Locust `events.request`, and calling `environment.runner.quit()` cleanly when all in-flight tasks finish) in `src/benchmark/locust_driver.py` (Depends: T036 | Test: verified with `C=2, N_total=6` against mocked server in `tests/integration/test_benchmark_runner.py` | Done: dispatches exact `N_total` closed-loop requests at concurrency `C` and terminates cleanly)
- [X] T038 [US5] Implement CLI benchmark runner (`python -m src.benchmark.runner --config <yaml>`) orchestrating config validation → `/ready` + `/model` pre-flight → complete `N_warmup` drain (`phase="warmup"`) → Locust steady-state run (`phase="steady_state"`) → `BenchmarkSummary` computation → JSON artifact export (`schema_version: "1.0.0"`, `metadata`, `summary`, `raw_records`) in `src/benchmark/runner.py` (Depends: T034, T035, T037 | Test: `pytest tests/integration/test_benchmark_runner.py -v` | Done: writes valid structured JSON artifact matching `contracts/benchmark-schema.md` §2)
- [X] T039 [P] [US5] Create versioned closed-loop benchmark YAML scenarios tuned for RTX 3060 6 GB (`benchmarks/configs/rtx3060_c1_stream.yaml`, `benchmarks/configs/rtx3060_c2_stream.yaml`, `benchmarks/configs/rtx3060_c4_stream.yaml`, `benchmarks/configs/rtx3060_c8_stream.yaml`, `benchmarks/configs/rtx3060_c1_sync.yaml`) (Depends: T033 | Test: unit test parses all YAML files in `benchmarks/configs/` through `BenchmarkConfig` | Done: all 5 scenarios validate cleanly with `temperature: 0.0` and deterministic prompts)
- [X] T040 [US6] Implement multi-run benchmark comparison CLI (`python -m src.benchmark.compare`) loading JSON run files, detecting hardware/model/serving/workload mismatches, and generating Markdown and CSV reports in `src/benchmark/compare.py` citing `data-model.md` (`ComparisonReport.report_name`, `ComparisonReport.generated_at_utc`, `ComparisonReport.runs`, `ComparisonReport.mismatch_warnings`, `ComparisonReport.methodology_notes`, `ComparisonReport.limitations`) (Depends: T033, T034 | Test: `pytest tests/unit/test_benchmark_compare.py -v` | Done: produces compliant `.md` and `.csv` reports matching `contracts/benchmark-schema.md` §3)
- [X] T041 [P] [US5] Write deterministic unit tests for all 9 benchmark metrics, R-7 percentile interpolation (`< 10^-6` precision), warm-up exclusion, non-streaming `N/A`, $O_i \in \{0, 1\}$, missing $I_i$, $N_{\text{ok}} = 0$, and YAML config validation in `tests/unit/test_benchmark_metrics.py` (Depends: T033, T034, T039 | Test: `pytest tests/unit/test_benchmark_metrics.py -v` | Done: 100% pass across all formulas and edge cases)
- [X] T042 [P] [US6] Write unit tests for Markdown/CSV comparison generation, `N/A` formatting (never coerced to `0`), mismatch warnings, and methodology/limitations sections in `tests/unit/test_benchmark_compare.py` (Depends: T040 | Test: `pytest tests/unit/test_benchmark_compare.py -v` | Done: 100% pass validating both `.md` and `.csv` outputs)
- [X] T043 [US5] Write end-to-end mocked benchmark runner integration test (pre-flight `/ready`+`/model`, warm-up drain, closed-loop Locust execution with mixed success/error/timeout responses, JSON export schema validation) in `tests/integration/test_benchmark_runner.py` (Depends: T038 | Test: `pytest tests/integration/test_benchmark_runner.py -v` | Done: proves full benchmark pipeline runs cleanly without GPU)

**Checkpoint**: Full reproducible benchmarking & comparative reporting subsystem is complete and verified.

---

## Phase 7: Giám sát (Monitoring — US4, Priority: P2)

**Goal**: Instrument Gateway Prometheus metrics, configure Prometheus scraping for both `api-gateway` and `vllm`, add optional Grafana dashboard under `--profile monitoring`, and document metric interpretation.  
**Independent Test**: Run `pytest tests/integration/test_metrics.py` verifying Prometheus exposition format & counters/gauges/histograms (including `in_flight` returning to `0` after disconnects); validate `docker compose --profile monitoring config` and live scrape targets.

- [X] T044 [US4] Implement Gateway Prometheus metrics registry (`gateway_requests_total`, `gateway_requests_in_flight`, `gateway_request_duration_seconds`, `gateway_ttft_seconds`, `gateway_upstream_errors_total`, `gateway_tokens_total`, `gateway_model_ready`) in `src/monitoring/metrics.py` (Depends: T003, T006 | Test: unit/integration check confirms valid Prometheus exposition output and zero sensitive labels | Done: all 7 gateway metrics registered with bounded label cardinality)
- [X] T045 [US4] Instrument `src/gateway/routes/generate.py`, `src/gateway/streaming.py`, and `src/gateway/routes/health.py` with Prometheus metric recording and expose `GET /metrics` (`text/plain; version=0.0.4`) in `src/gateway/routes/health.py` (Depends: T019, T025, T044 | Test: `pytest tests/integration/test_metrics.py -v` | Done: sync/stream requests, TTFT, errors, tokens, `in_flight`, and `model_ready` update accurately and appear on `/metrics`)
- [X] T046 [P] [US4] Write integration tests for `GET /metrics` verifying counter increments (success/error/timeout), `gateway_ttft_seconds` observation on streaming, `gateway_tokens_total`, `gateway_model_ready` toggle (`0`/`1`), `gateway_requests_in_flight == 0` after early disconnect, and zero prompt/secret leakage in `tests/integration/test_metrics.py` (Depends: T045 | Test: `pytest tests/integration/test_metrics.py -v` | Done: all operational metrics assertions pass)
- [X] T047 [P] [US4] Create Prometheus scrape configuration (`deploy/monitoring/prometheus.yml` targeting `api-gateway:8080/metrics` and `vllm:8000/metrics`) and add `prometheus` service (`prom/prometheus:v2.55.1`) under `profiles: ["monitoring"]` in `docker-compose.yml` (Depends: T030, T045 | Test: `docker compose --env-file .env.example --profile monitoring config` validates cleanly | Done: Prometheus scrapes both Gateway and vLLM native metrics on `openllm-net`)
- [X] T048 [US4] *(Optional Enhancement)* Add optional `grafana` service (`grafana/grafana:11.3.1`) under `profiles: ["monitoring"]` in `docker-compose.yml` with provisioned Prometheus datasource (`deploy/monitoring/grafana/provisioning/datasources/prometheus.yml`), dashboard provider (`deploy/monitoring/grafana/provisioning/dashboards/dashboards.yml`), and starter overview dashboard (`deploy/monitoring/grafana/dashboards/openllm-overview.json`) (Depends: T047 | Test: `docker compose --env-file .env.example --profile monitoring config` validates and JSON dashboard parses cleanly | Done: optional Grafana boots pre-wired to Prometheus with zero manual UI setup)
- [X] T049 [P] [US4] Document Gateway metrics, vLLM native inference/KV-cache metrics (`vllm:kv_cache_usage_perc`, `vllm:num_requests_waiting`, `vllm:time_to_first_token_seconds`, `vllm:time_per_output_token_seconds`), PromQL examples, and GPU/bottleneck interpretation in `docs/monitoring.md` (Depends: T045, T047 | Test: verify every documented metric name matches `src/monitoring/metrics.py` and vLLM native metrics | Done: clear operator guide for interpreting serving health and saturation)

**Checkpoint**: Full observability across API Gateway and vLLM is instrumented, tested, and optionally visualizable via `--profile monitoring`.

---

## Phase 8: Xác thực cuối cùng và Tài liệu hóa (Final Validation & Documentation — Polish)

**Purpose**: Record Architecture Decision Records, finalize operator & deployment documentation and root `README.md`, execute full automated quality/test gates, and run live RTX 3060 6 GB end-to-end validation & benchmark report generation.

- [X] T050 [P] Author concise Architecture Decision Records (`docs/adr/ADR-001-decoupled-serving.md`, `docs/adr/ADR-002-gateway-vllm-adapter.md`, `docs/adr/ADR-003-sse-streaming-cancellation.md`, `docs/adr/ADR-004-closed-loop-benchmarking.md`, `docs/adr/ADR-005-monitoring-profile.md`, `docs/adr/ADR-006-config-secrets-cache.md`) summarizing decisions, rationale, and trade-offs from `research.md` (Depends: T001 | Test: verify links and consistency with `plan.md` | Done: all 6 key architectural decisions documented per Constitution Principle VII)
- [X] T051 [P] Write detailed deployment, operations, and troubleshooting guide (GPU prerequisites, NVIDIA Container Toolkit, `.env` configuration, Docker Compose core vs `--profile monitoring`, cold-start vs ready, graceful shutdown, and 6 GB laptop GPU OOM/thermal/cache troubleshooting) in `docs/deployment.md` (Depends: T030, T047, T013 | Test: cross-check commands against `docker-compose.yml` and `.env.example` | Done: reproducible deployment manual ready for external operators)
- [X] T052 Write comprehensive root `README.md` covering project goal, architecture diagram, RTX 3060 6 GB hardware validation, quickstart setup, sync & SSE API examples (`curl`), benchmarking workflow & comparison report summary, monitoring overview, troubleshooting pointers, and an honest **Known Limitations & Out of Scope** section (Depends: T013, T049, T050, T051 | Test: verify all internal links and CLI/API examples match implemented paths and contracts | Done: `README.md` satisfies Constitution Principle IX end-to-end)
- [X] T053 Run full automated static quality and test gates (`ruff check src tests`, `ruff format --check src tests`, `mypy src`, and `pytest -v` covering unit, integration, streaming, metrics, and benchmark calculation suites) on development host (Depends: T020, T021, T022, T026, T027, T031, T041, T042, T043, T046 | Test: all 4 commands exit `0` | Done: 0 lint/format/type errors and 100% passing automated tests)
- [ ] T054 Execute live end-to-end validation and concurrency sweep (`C = 1, 2, 4, 8`) on target **RTX 3060 Laptop 6 GB** host following `specs/001-openllm-serving-benchmark/quickstart.md` (verify cold-start `/health` vs `/ready`, live sync & SSE streaming + early disconnect `in_flight == 0`, Prometheus targets `UP`, run `src.benchmark.runner` for `rtx3060_c{1,2,4,8}_stream.yaml`, and generate final report `benchmarks/reports/rtx3060-concurrency-sweep.md` & `.csv`) (Depends: T032, T038, T040, T047, T053 | Test: verify generated JSON artifacts and Markdown/CSV comparison report contain all 9 metrics, hardware metadata, warm-up separation, and methodology/limitations | Done: reproducible live benchmark report generated and verified on target GPU)

---

## Dependencies & Execution Order

### Phase Dependency Graph

```text
Phase 1: Project Foundation (T001–T007)  [BLOCKS ALL]
   │
   ▼
Phase 2: Model Serving [US1] (T008–T013)
   │
   ▼
Phase 3: Inference API [US2/US1/US4] (T014–T022)
   │
   ├──────────────────────────────┐
   ▼                              ▼
Phase 4: Streaming [US3]        (Can prep Phase 6 pure-Python
(T023–T028)                      config/metrics/compare T033–T036,
   │                             T039–T042 in parallel!)
   ▼
Phase 5: Docker Deployment [US7] (T029–T032)
   │
   ├──────────────────────────────┐
   ▼                              ▼
Phase 6: Benchmarking [US5/US6] Phase 7: Monitoring [US4]
(T033–T043)                     (T044–T049)
   │                              │
   └──────────────┬───────────────┘
                  ▼
Phase 8: Final Validation & Documentation (T050–T054)
```

### User Story Independent Test Criteria

- **US1 (Model Serving & Profile)**: Verified via `tests/unit/test_vllm_client.py`, `tests/integration/test_health_and_model.py`, and live `scripts/verify_vllm.py`.
- **US2 (Sync Text Generation)**: Verified via `tests/unit/test_schemas.py` and `tests/integration/test_generate_sync.py`.
- **US3 (SSE Streaming & Disconnect)**: Verified via `tests/unit/test_sse_formatting.py`, `tests/integration/test_generate_stream.py`, and live `scripts/smoke_stream.py`.
- **US4 (Health, Readiness & Metrics)**: Verified via `tests/integration/test_health_and_model.py` and `tests/integration/test_metrics.py`, plus live Prometheus target check.
- **US5 (Concurrent Load Benchmarking)**: Verified via `tests/unit/test_benchmark_metrics.py`, `tests/integration/test_benchmark_runner.py`, and live `C = 1, 2, 4, 8` runs.
- **US6 (Benchmark Comparison Reports)**: Verified via `tests/unit/test_benchmark_compare.py` and generated `.md`/`.csv` reports.
- **US7 (Docker Compose Deployment)**: Verified via `tests/unit/test_docker_config.py`, `docker compose config`, and live `scripts/verify_compose.py`.

---

## Parallel Execution Examples

### Parallel Wave — Phase 1 (after T001)
```text
T002 [P] pyproject.toml (ruff, mypy, pytest)
T003 [P] requirements*.txt pinned dependencies
T004 [P] .env.example
```

### Parallel Wave — Phase 3 Tests & Independent Routes (after T016)
```text
T018 [P] [US1] GET /model in src/gateway/routes/model.py
T019 [P] [US4] GET /health & GET /ready in src/gateway/routes/health.py
T020 [P] [US2] Unit tests in tests/unit/test_schemas.py
```

### Parallel Wave — Phase 6 Pure-Python Benchmark Modules (after T033)
```text
T034 [P] [US5] 9-metric & R-7 engine in src/benchmark/metrics.py
T035 [P] [US5] Hardware & /model metadata collector in src/benchmark/metadata.py
T036 [P] [US5] SSE/HTTP timing client in src/benchmark/sse_client.py
T039 [P] [US5] Versioned YAML scenarios in benchmarks/configs/*.yaml
```

### Parallel Wave — Phase 7 & Phase 8 Documentation
```text
T047 [P] [US4] Prometheus config + Compose profile
T049 [P] [US4] docs/monitoring.md
T050 [P] docs/adr/*.md
T051 [P] docs/deployment.md
```

---

## Implementation Strategy (MVP First, Incremental Delivery)

1. **Core Serving MVP (Phases 1 → 5, Tasks T001–T032)**: Delivers a working, containerized, GPU-validated LLM serving platform with sync + SSE streaming, strict validation, health/readiness isolation, and full mocked unit/integration tests. Stop and validate end-to-end before adding benchmarking/monitoring.
2. **Core Benchmarking MVP (Phase 6, Tasks T033–T043)**: Adds reproducible closed-loop Locust load testing, deterministic R-7 metrics, raw+summary JSON export, and Markdown/CSV comparison reports.
3. **Observability & Optional Enhancement (Phase 7, Tasks T044–T049)**: Adds Gateway Prometheus `/metrics` + Prometheus scraping (`T044`–`T047`, `T049`), keeping Grafana (`T048`) strictly optional under `--profile monitoring`.
4. **Final Verification & Portfolio Polish (Phase 8, Tasks T050–T054)**: Completes ADRs, deployment guide, `README.md`, full automated CI checks, and live RTX 3060 6 GB concurrency sweep report.
