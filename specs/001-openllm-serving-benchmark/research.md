# Technical Research & Architectural Decisions: OpenLLM Serving & Benchmark

**Feature**: `001-openllm-serving-benchmark`  
**Date**: 2026-12-14  
**Scope**: Hardware compatibility verification, technology stack validation, and Key Technical Decisions / Trade-offs (ADRs) for MVP implementation planning.

---

## 1. Hardware Compatibility & Model/Serving Validation

### 1.1 Verified Hardware Profile (Actual User Environment)

Two distinct machines were explicitly identified and verified:

| Role | Hardware | Architecture / Compute Capability | VRAM | Compatibility Verdict |
|------|----------|-----------------------------------|------|-----------------------|
| **Target Serving & Benchmark Host** (user-confirmed) | **NVIDIA GeForce RTX 3060 Laptop GPU** (+ integrated AMD Radeon 497 MB) | Ampere (GA106), **SM 8.6** | **6 GB (6144 MiB)** | **Compatible with official vLLM** (native BF16, FP16, FlashAttention-2, AWQ INT4 Marlin). Requires strict VRAM budgeting (`max_model_len`, `gpu_memory_utilization`, `max_num_seqs`). |
| **Local Development Host** (`nvidia-smi` probed) | **NVIDIA Quadro P2000** (Windows, Driver `573.44`, Python `3.11.9`, Docker `29.8.2`) | Pascal (GP106), **SM 6.1** | **5 GB (5120 MiB)** | **NOT compatible with official vLLM** (official vLLM requires SM ≥ 7.0/7.5). Used strictly for coding, static checks, and automated mocked `pytest` test suites. |

### 1.2 VRAM Budget Calculation for `Qwen/Qwen2.5-1.5B-Instruct` on RTX 3060 Laptop (6 GB)

Verified model architecture parameters from `Qwen/Qwen2.5-1.5B-Instruct` (`config.json`):
- Parameters: `~1.54B`
- `num_hidden_layers`: `28`
- `hidden_size`: `1536`
- `num_attention_heads`: `12` (`head_dim = 128`)
- `num_key_value_heads`: `2` (Grouped-Query Attention — GQA)

**Memory breakdown in `bfloat16` (2 bytes/param — native Ampere Tensor Core format on SM 8.6)**:
1. **Model weights**: $1.54 \times 10^9 \times 2\text{ B} \approx \mathbf{3.08\text{ GB}}$
2. **KV Cache per token** (28 layers × 2 [K, V] × 2 KV heads × 128 head_dim × 2 bytes):
   $$28 \times 2 \times 2 \times 128 \times 2 = 28{,}672\text{ bytes} \approx \mathbf{28\text{ KB/token}}$$
3. **vLLM runtime + PyTorch CUDA context + activation/CUDA graph overhead**: `~0.9–1.2 GB` (reducible by `~0.4–0.7 GB` with `--enforce-eager` if laptop desktop display consumes VRAM).
4. **Target VRAM budget with `--gpu-memory-utilization 0.85`** (leaves `~0.9 GB` safety margin for Windows/WSL2/Linux desktop display and driver allocations on a laptop GPU):
   - Total vLLM allocation: $6.0\text{ GB} \times 0.85 \approx \mathbf{5.10\text{ GB}}$
   - Remaining KV cache pool: $5.10 - 3.08 - 1.00 \approx \mathbf{1.02\text{ GB}}$
   - KV cache token capacity: $\frac{1.02 \times 1024^2\text{ KB}}{28\text{ KB/token}} \approx \mathbf{38{,}000\text{ tokens}}$

**Concurrent workload headroom validation (with `--max-model-len 4096`)**:
- Typical benchmark workload (`prompt ~256–512 tokens`, `output ~128–256 tokens`, total `~768 tokens/request`):
  - `C = 1`: `~768` KV tokens (`~21 MB`)
  - `C = 4`: `~3,072` KV tokens (`~86 MB`)
  - `C = 8`: `~6,144` KV tokens (`~172 MB`)
  - `C = 16`: `~12,288` KV tokens (`~344 MB`)
- Even at worst-case 8 concurrent 4K-context requests (`32,768` tokens = `~917 MB`), KV cache fits within the `~1.02 GB` pool without preemption.

### 1.3 Serving Configuration Recommendation & Laptop VRAM Contingency

- **Primary Validated Serving Profile (RTX 3060 Laptop 6 GB, SM 8.6)**:
  - Model: `Qwen/Qwen2.5-1.5B-Instruct`
  - `--dtype bfloat16` (native SM 8.6; avoids FP16 overflow while maximizing Ampere Tensor Core throughput)
  - `--max-model-len 4096` (caps worst-case KV cache per request instead of Qwen2.5's 32K default, which would OOM 6 GB VRAM)
  - `--gpu-memory-utilization 0.85` (protects laptop display/OS VRAM stability; configurable via `.env`)
  - `--max-num-seqs 16` (aligns with 6 GB single-GPU concurrency sweep; configurable via `.env`)
  - Note on FP8: **Do NOT use FP8 quantization** on RTX 3060 (SM 8.6); native FP8 Tensor Cores require Ada Lovelace / Hopper (SM ≥ 8.9).
- **Verified Low-VRAM Contingency Profile** (if laptop OS/display holds > 1 GB VRAM):
  - Option A: Enable `VLLM_ENFORCE_EAGER=true` (`--enforce-eager`) to eliminate CUDA graph memory overhead (`~0.5 GB` saved, slight decode latency trade-off).
  - Option B: Switch `MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct-AWQ` with `VLLM_QUANTIZATION=awq_marlin` (~1.1 GB weights, ~3.0+ GB KV cache headroom on SM 8.6).
- **Important GPU Requirement Check**: On the target laptop (which has both AMD Radeon iGPU and NVIDIA RTX 3060 dGPU), Docker Compose MUST explicitly target the NVIDIA GPU (`driver: nvidia`, `capabilities: [gpu]`), and vLLM runs GPU-only fail-fast if NVIDIA Container Toolkit is misconfigured (zero silent CPU fallback per Clarifications Q2).

---

## 2. Technology Stack Compatibility Verification

| Component | Selected Technology | Pinned Version Policy | Compatibility & Rationale |
|-----------|---------------------|-----------------------|---------------------------|
| **Language & Runtime** | Python `3.11` (`python:3.11-slim` in Docker) | `3.11.x` | Fully supported by FastAPI, Pydantic v2, httpx, Locust 2.x, Pytest, prometheus-client; matches dev host `Python 3.11.9`. |
| **API Gateway** | FastAPI + Uvicorn + Pydantic v2 + `httpx` | Pinned in `requirements.txt` / `pyproject.toml` | Native async streaming (`StreamingResponse`), strict Pydantic v2 validation, async `httpx.AsyncClient` with granular connect/read timeouts and clean stream cancellation. |
| **Inference Engine** | vLLM (`vllm/vllm-openai`) | Pinned release tag (e.g., `vllm/vllm-openai:v0.7.3`) | Official CUDA 12 image supports Ampere SM 8.6, Qwen2.5, continuous batching, PagedAttention, native `/v1/chat/completions` with `stream_options={"include_usage": true}`, `/health`, `/v1/models`, and Prometheus `/metrics`. |
| **Load / Benchmark Driver** | Locust 2.x (headless programmatic / CLI mode) + Pure-Python Metrics Engine | Pinned in `requirements-bench.txt` | Locust 2.x drives closed-loop concurrent virtual users (`C` greenlets, `wait_time=constant(0)`) over a bounded prompt queue, while a standalone Python module computes exact R-7 percentiles and all 9 spec metrics. |
| **Testing** | Pytest + `pytest-asyncio` + `respx` + `httpx.AsyncClient` (`ASGITransport`) | Pinned in `requirements-dev.txt` | Enables fast, deterministic unit tests, mocked vLLM integration tests (sync, SSE streaming, disconnects, timeouts, upstream failures), and benchmark math verification (`< 10^-6` tolerance) on any non-GPU machine. |
| **Structured Logging** | `structlog` (JSON stdout) | Pinned | Emits machine-parseable JSON logs with bound `request_id`, component, latency, status, and sanitized error codes; zero `print()` statements. |
| **Metrics & Monitoring** | `prometheus-client` + Prometheus + optional Grafana | Pinned Docker image tags (`prom/prometheus:v2.55.1`, `grafana/grafana:11.3.1`) | Scrapes both `api-gateway:8080/metrics` and `vllm:8000/metrics`; Prometheus & optional Grafana placed under Docker Compose `--profile monitoring` to keep core MVP lightweight. |
| **Containerization** | Docker + Docker Compose v2 | Reproducible `Dockerfile` + `docker-compose.yml` | Single internal bridge network, persistent HuggingFace model cache volume, container healthchecks, and `.env`-driven configuration. |

---

## 3. Key Technical Decisions & Trade-offs (ADRs)

### ADR-001: Decoupled Two-Container Serving Architecture (FastAPI Gateway ↔ vLLM Server)

- **Decision**: Run `api-gateway` (FastAPI/Uvicorn) and `vllm` (`vllm/vllm-openai`) as two separate containers in Docker Compose communicating over a private Docker bridge network, with **zero** model weights or PyTorch/vLLM imports inside the FastAPI process.
- **Rationale**:
  - Prevents loading duplicate copies of the model across Uvicorn workers (which would immediately OOM a 6 GB GPU).
  - Decouples API availability (`/health = 200`) from model loading/crash states (`/ready = 503`), fulfilling US1, US4, and Constitution Principle II.
  - Keeps `api-gateway` container lightweight (`python:3.11-slim`, ~150 MB), fast to rebuild, and testable without GPU drivers.
  - Runs FastAPI with `1` async Uvicorn worker in MVP (fully non-blocking via `asyncio` + `httpx.AsyncClient`, easily handling hundreds of concurrent SSE streams while keeping in-process Prometheus counters exact without multiprocess registry overhead).
- **Alternatives Considered**:
  - *In-process vLLM `AsyncLLMEngine` inside FastAPI*: Rejected because it couples API lifecycle to model crashes/OOM, bloats the API container with multi-GB CUDA images, prevents independent health vs readiness isolation, and risks multi-worker GPU duplication.
  - *Exposing vLLM directly without a gateway*: Rejected because vLLM does not enforce custom prompt/generation bounds, unified sanitized error envelopes, custom typed SSE (`token`/`done`/`error`), or gateway-level operational controls required by the spec.

### ADR-002: Custom External REST API + Internal vLLM OpenAI-Compatible Adapter

- **Decision**: Expose the spec-mandated custom minimal REST API externally (`POST /v1/generate`, `POST /v1/generate/stream`, `GET /model`, `GET /health`, `GET /ready`, `GET /metrics`), while internally calling vLLM's native OpenAI-compatible HTTP API (`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`) through a dedicated `InferenceClient` adapter interface.
- **Rationale**:
  - Reuses vLLM's production-hardened HTTP server (`vllm/vllm-openai`), continuous batching, tokenization, and **Qwen2.5-1.5B-Instruct's official ChatML chat template** automatically by wrapping external `prompt` into `messages: [{"role": "user", "content": prompt}]`.
  - Passes `stream_options: {"include_usage": true}` on streaming requests so vLLM emits exact `prompt_tokens`, `completion_tokens`, and `total_tokens` in the final stream chunk — giving accurate token throughput and Aggregate Throughput without duplicating tokenizers in FastAPI.
  - Preserves Constitution Principle I (business logic isolated from inference engine via `InferenceClient` protocol/ABC), making it straightforward to mock in tests or swap backends later.
- **Alternatives Considered**:
  - *Calling vLLM `/v1/completions` (raw text completion)*: Rejected as default for `Qwen2.5-1.5B-Instruct` because instruction-tuned Qwen2.5 models expect ChatML formatting (`<|im_start|>user...`); raw `/v1/completions` produces degraded outputs unless FastAPI duplicates tokenizer/chat-template logic (violating the constraint against duplicating engine functionality).
  - *Building a custom Python gRPC/HTTP server wrapping vLLM*: Rejected as over-engineering (violates Constitution Principle I & VIII).

### ADR-003: End-to-End Streaming Protocol & Client Disconnect Propagation

- **Decision**: Use **Server-Sent Events (`text/event-stream`)** with typed events (`event: token`, `event: done`, `event: error`) carrying JSON payloads, streamed end-to-end with zero full-response buffering (`X-Accel-Buffering: no`, `Cache-Control: no-cache`). Propagate client disconnects immediately by closing the upstream `httpx` streaming context manager in a `finally` block (plus checking `request.is_disconnected()`), which closes the upstream TCP connection and causes vLLM to abort the in-flight sequence on GPU.
- **Rationale**:
  - Directly satisfies Clarifications Q3 and US3 (distinguishing chunks, end-of-stream, and mid-stream errors; preventing orphaned GPU generation).
  - Allows the benchmark runner to measure exact TTFT at the arrival of the first non-empty `event: token` frame and exact ITL across `[t_first, t_end]`.
  - Handles mid-stream failures cleanly: once HTTP `200 text/event-stream` headers are flushed, HTTP status cannot change, so upstream timeouts or errors emit a sanitized `event: error` frame before closing the stream gracefully.
- **Alternatives Considered**:
  - *Buffering full upstream output then chunking*: Rejected — destroys true TTFT/ITL and breaks incremental delivery.
  - *Unstructured `data: [DONE]` SSE*: Rejected in Clarifications Q3 because explicit named events (`token`/`done`/`error`) make error and completion parsing unambiguous.

### ADR-004: Benchmark Workload Strategy — Closed-Loop vs Open-Loop & Locust Integration

- **Decision**: Implement a **closed-loop** fixed-concurrency (`C`) benchmark runner using **Locust 2.x** in headless mode (`wait_time = constant(0)`) fed by a pre-loaded bounded prompt queue (`N_total` steady-state requests), preceded by a distinct synchronous/concurrent warm-up phase (`N_warmup` requests) that drains completely before steady-state begins. Delegate all 9 metric calculations, R-7 percentile interpolation, JSON export, and Markdown/CSV comparison reports to pure, framework-independent Python modules.
- **Closed-Loop vs Open-Loop Analysis**:
  - **Closed-loop (fixed concurrency $C$)**: Maintains at most $C$ simultaneous in-flight requests; each virtual user dispatches request $k+1$ only after request $k$ completes or times out. *Strengths*: Predictable GPU load, directly answers "how do TTFT, latency, and throughput scale at `C = 1, 2, 4, 8, 16`?", never builds unbounded client-side queues, highly reproducible. *Limitation*: Exhibits **coordinated omission** — if the server stalls, virtual users slow down too, so tail latency under constant external arrival rates can appear lower than under an open-loop arrival process.
  - **Open-loop (target arrival rate $\lambda$ RPS / Poisson)**: Dispatches requests on an independent schedule regardless of server response time. *Strengths*: Captures realistic saturation queueing and avoids coordinated omission. *Weaknesses*: Adds scheduling complexity, requires arrival-rate calibration per GPU to avoid runaway client memory exhaustion, and is out of scope for MVP (Clarifications Q4).
  - **MVP Choice**: Closed-loop only, with mandatory methodology documentation in every generated report explicitly disclosing the closed-loop model and its coordinated-omission limitation.
- **Why decouple metrics computation from Locust's built-in stats**:
  - Locust's internal `StatsEntry` rounds latency percentiles into approximate buckets, does not compute LLM-specific TTFT/ITL/Aggregate Token Throughput, and does not strictly separate warm-up vs steady-state raw artifacts.
  - Using Locust as the concurrent virtual-user engine (with a shared `gevent.queue.Queue` of exactly `N_total` tasks + `environment.runner.quit()` on drain) while our `MetricsCollector` records exact `time.perf_counter()` timestamps (`t_req`, `t_first`, `t_end`) into raw JSON records gives us both industry-standard Locust load execution AND `< 10^-6` mathematically verifiable R-7 percentiles!
- **Alternatives Considered**:
  - *Relying purely on Locust CSV output*: Rejected because Locust does not natively capture TTFT, ITL, token counts, or exact R-7 percentiles.
  - *Replacing Locust entirely with custom `asyncio` loop*: Rejected because the user explicitly selected Locust as part of the technology stack; combining Locust headless execution with our pure-Python collector/aggregator cleanly satisfies both stack requirements and exact metric fidelity.

### ADR-005: Monitoring & Observability (Prometheus + Optional Grafana + GPU Metrics)

- **Decision**: Expose Prometheus metrics from both `api-gateway` (`/metrics` via `prometheus-client`) and `vllm` (native `/metrics`), scraped by a `prometheus` container. Place `prometheus` and optional `grafana` (with pre-provisioned dashboard) under Docker Compose `--profile monitoring` so the core serving stack runs standalone or with full observability via one flag. Hardware GPU telemetry is captured via vLLM's native KV-cache/engine metrics and host `nvidia-smi` probing in benchmark metadata; dedicated `dcgm-exporter` container integration is deferred as a post-MVP optional add-on.
- **Rationale**:
  - Gives full visibility across application/request metrics (FastAPI), inference & KV-cache metrics (vLLM native Prometheus metrics), and GPU hardware metadata (`nvidia-smi` during benchmark runs) without adding heavy hardware-exporter container complexity to a 6 GB laptop GPU MVP.
  - Avoids imposing mandatory Grafana container overhead on minimal single-command serving tests while making observability one flag away (`docker compose --profile monitoring up`).
- **Alternatives Considered**:
  - *Building a custom metrics store or web UI*: Rejected — violates Scope Control (UI dashboard is Out of Scope) and duplicates Prometheus/Grafana.

### ADR-006: Configuration, Secrets & Model Cache Management

- **Decision**: Centralize gateway and benchmark settings in typed Pydantic `BaseSettings` classes loaded from environment variables (with fail-fast validation on startup), provide a complete `.env.example` with safe defaults tailored to the 6 GB RTX 3060 Laptop GPU, mount a persistent Docker named volume (`hf_cache:/root/.cache/huggingface`) for HuggingFace model weights, and pass optional `HF_TOKEN` solely via environment variable (never baked into images, configs, logs, or API responses).
- **Rationale**:
  - Guarantees Constitution Principles IV & VI (reproducibility, zero hardcoded secrets, fast restarts without re-downloading multi-GB weights).
- **Alternatives Considered**:
  - *Baking model weights into Docker image*: Rejected — creates massive non-portable images and breaks model configurability via environment variables.
