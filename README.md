# OpenLLM Serving & Benchmark

A modular, production-oriented, single-node **LLMOps** platform for self-hosting an open-source LLM with **vLLM**, serving synchronous and Server-Sent Events (**SSE**) streaming inference through a hardened **FastAPI** gateway, monitoring with **Prometheus** (+ optional **Grafana**), and running reproducible closed-loop concurrent benchmarks with **Locust**.

---

## Architecture Overview

```mermaid
flowchart LR
    Client["Client / Developer"] --> GW["API Gateway\n(FastAPI + Uvicorn, 1 worker)\n:8080"]
    Bench["Benchmark Runner\n(Locust Closed-Loop + R-7 Engine)"] --> GW
    GW -- "Internal Docker Network (openllm-net)\n/v1/chat/completions, /health, /v1/models" --> VLLM["Inference Server\n(vLLM OpenAI Server)\nGPU: RTX 3060 6 GB\n:8000 (internal)"]
    VLLM --- Cache[("Volume: hf_cache")]
    Prom["Prometheus (--profile monitoring)\n:9090"] -- "Scrape /metrics" --> GW
    Prom -- "Scrape /metrics" --> VLLM
    Graf["Grafana (Optional)\n:3000"] --> Prom
    Bench --> Reports[("JSON Raw+Summary\nMarkdown & CSV Reports")]
```

### Key Design Highlights
- **Decoupled 2-Container Serving**: `api-gateway` (`python:3.11.9-slim`, non-root) never loads model weights; `vllm` (`vllm/vllm-openai:v0.7.3`) owns GPU execution, PagedAttention, continuous batching, ChatML formatting, and token counting.
- **Health vs Readiness Separation**: `GET /health` always reports API process liveness (`200`), while `GET /ready` probes live vLLM health & model registration (`503` during cold start or failures, `200` when ready).
- **Hardened Validation & Sanitized Errors**: Strict Pydantic v2 validation (`extra="forbid"`, configurable `MAX_PROMPT_CHARS`/`MAX_GENERATION_TOKENS`), explicit connect/read/overall timeouts (`504`), and unified sanitized `ErrorResponse` envelopes (zero stack traces or secrets leaked).
- **True End-to-End SSE Streaming**: Typed named events (`event: token`, `event: done`, `event: error`) with `stream_options={"include_usage": true}` and guaranteed upstream socket cancellation on early client disconnect.
- **Reproducible Benchmarking**: Strictly separates cold-start model load, warm-up drain, and closed-loop steady-state concurrency sweeps (`C = 1, 2, 4, 8`), computing all 9 specification metrics with exact R-7 linear interpolation percentiles, raw JSON persistence, and Markdown/CSV comparison reports.

---

## Hardware Validation

| Role | Verified GPU | Architecture / SM | VRAM | Status |
|------|--------------|-------------------|------|--------|
| **Target Serving & Benchmark Host** | **NVIDIA GeForce RTX 3060 Laptop GPU** | Ampere, **SM 8.6** | **6 GB** | **Verified Live** (`Qwen/Qwen2.5-1.5B-Instruct`, `bfloat16`, `max_model_len=4096`, `gpu_memory_utilization=0.85`, `max_num_seqs=16`) |
| **Local Dev / CI Host** | CPU-only or NVIDIA Quadro P2000 | Pascal, **SM 6.1** | 5 GB | Coding, `ruff`, `mypy`, and full mocked `pytest` suite (official vLLM does not support SM 6.1; no CPU fallback per spec). |

See [docs/gpu-compatibility.md](docs/gpu-compatibility.md) for VRAM calculations (`~3.08 GB` weights + `~28 KB/token` GQA KV cache) and laptop VRAM contingencies (`--enforce-eager` / `Qwen2.5-1.5B-Instruct-AWQ`).

---

## Quickstart

### 1. Configure & Launch via Docker Compose (GPU Host)
```bash
cp .env.example .env

# Core serving stack (vLLM + API Gateway)
docker compose --env-file .env up -d --build

# Optional: include Prometheus (:9090) + Grafana (:3000)
docker compose --env-file .env --profile monitoring up -d --build
```

**Adjusting `.env` for other NVIDIA GPUs** (defaults are safe for 6 GB Ampere+ GPUs):

| Your NVIDIA GPU | Compute Capability | Recommended `.env` Adjustments |
|-----------------|--------------------|--------------------------------|
| **Turing** (T4, RTX 2060–2080 Ti) | `SM 7.5` | Set `VLLM_DTYPE=float16` (Turing does not support native `bfloat16`). |
| **Ampere / Ada 6–8 GB** (RTX 3060/4060) | `SM 8.6 / 8.9` | Works out of the box with `.env.example` defaults (`bfloat16`, `4096` ctx). If laptop desktop VRAM is tight, set `VLLM_GPU_MEMORY_UTILIZATION=0.75` and `VLLM_ENFORCE_EAGER=true`. |
| **Ampere / Ada / Hopper 16–24 GB+** (L4, A10G, RTX 3090/4090, A100, H100) | `SM >= 8.0` | Works out of the box; optionally increase `VLLM_MAX_MODEL_LEN=8192`, `VLLM_MAX_NUM_SEQS=32`, or switch `MODEL_NAME` to a larger model (e.g., `Qwen/Qwen2.5-7B-Instruct`). |
| **Pascal / older (`SM < 7.5`) or CPU / Mac** | — | Not supported by official vLLM (see Step 5 below to run all `102` automated tests without a GPU). |

### 2. Verify Health, Readiness & Model Profile
```bash
curl -i http://localhost:8080/health
curl -i http://localhost:8080/ready
curl -s http://localhost:8080/model
```

### 3. Synchronous & Streaming Inference Examples
```bash
# Synchronous generation
curl -s -X POST http://localhost:8080/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Explain PagedAttention in two concise sentences.","max_tokens":128,"temperature":0.2}'

# SSE streaming generation (event: token -> event: done)
curl -N -X POST http://localhost:8080/v1/generate/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Count from 1 to 10.","max_tokens":64,"temperature":0.0}'
```

### 4. Run Reproducible Concurrent Benchmarks & Generate Comparison Reports
The versioned `benchmarks/configs/rtx3060_c*.yaml` files provide 6 GB-safe baseline scenarios that work on any supported NVIDIA GPU (hardware specs are auto-detected via `nvidia-smi`). Copy and customize them if you want higher concurrency or longer contexts on larger GPUs.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-bench.txt -r requirements-dev.txt

python -m src.benchmark.runner --config benchmarks/configs/rtx3060_c1_stream.yaml
python -m src.benchmark.runner --config benchmarks/configs/rtx3060_c2_stream.yaml
python -m src.benchmark.runner --config benchmarks/configs/rtx3060_c4_stream.yaml
python -m src.benchmark.runner --config benchmarks/configs/rtx3060_c8_stream.yaml

python -m src.benchmark.compare \
  --inputs benchmarks/results/*_rtx3060-c*.json \
  --out-dir benchmarks/reports \
  --name rtx3060-concurrency-sweep
```

### 5. Automated Testing & Static Quality Gates (No GPU Required)
```bash
ruff check src tests scripts
ruff format --check src tests scripts
mypy src tests scripts
pytest -v
```

---

## Verified Benchmark Results (RTX 3060 Laptop 6 GB)

Full reproducible report: [benchmarks/reports/rtx3060-concurrency-sweep.md](benchmarks/reports/rtx3060-concurrency-sweep.md) | [CSV](benchmarks/reports/rtx3060-concurrency-sweep.csv)  
Model: `Qwen/Qwen2.5-1.5B-Instruct` (`bfloat16`, `max_model_len=4096`, `gpu_memory_utilization=0.85`, `max_tokens=128`, `temperature=0.0`, SSE streaming, closed-loop):

| Concurrency (`C`) | `N_ok / N` | TTFT P50 / P95 (ms) | E2E P50 / P95 (ms) | ITL P50 (ms/tok) | Output TPS | Aggregate TPS | Successful RPS | Error % |
|-------------------|------------|---------------------|--------------------|------------------|------------|---------------|----------------|---------|
| `1` | `20/20` | `29.01 / 31.08` | `1562.77 / 1622.19` | `12.11` | `81.02` | `116.09` | `0.750` | `0.00%` |
| `2` | `24/24` | `29.45 / 47.07` | `1711.29 / 1757.28` | `13.25` | `142.37` | `204.00` | `1.318` | `0.00%` |
| `4` | `32/32` | `34.69 / 396.69` | `1778.93 / 1910.21` | `13.71` | `261.09` | `374.11` | `2.417` | `0.00%` |
| `8` | `40/40` | `57.44 / 1169.36` | `1896.59 / 2806.65` | `14.57` | `417.08` | `597.16` | `3.852` | `0.00%` |

**Key Engineering Takeaway**: Continuous batching scales aggregate output throughput **5.15x** (`81.02 -> 417.08 tokens/s`) from `C = 1` to `C = 8` with only a ~20% ITL increase (`12.11 -> 14.57 ms/tok`) and `0%` errors, while TTFT P95 reveals the exact onset of prefill queueing pressure at `C = 4..8`.

---

## Documentation Index

- [docs/deployment.md](docs/deployment.md) — Detailed setup, Compose operations, graceful shutdown, and troubleshooting.
- [docs/gpu-compatibility.md](docs/gpu-compatibility.md) — Hardware requirements, VRAM sizing math, and 6 GB contingencies.
- [docs/monitoring.md](docs/monitoring.md) — Gateway & vLLM Prometheus metrics reference and PromQL queries.
- [docs/adr/](docs/adr/) — Architecture Decision Records (`ADR-001` through `ADR-006`).
- [specs/001-openllm-serving-benchmark/](specs/001-openllm-serving-benchmark/) — Formal Spec Kit specification, plan, data model, OpenAPI 3.1 contract, and task breakdown.

---

## Known Limitations & Out of Scope (MVP)

- **Closed-Loop Workload Model**: Benchmark runner implements fixed-concurrency (`C`) closed-loop load generation only; open-loop arrival-rate (Poisson) load generation is deferred post-MVP, so tail latencies under constant external arrival rates are subject to *coordinated omission* (explicitly disclosed in every generated report).
- **GPU-Only Fail-Fast Serving**: Official vLLM requires NVIDIA Compute Capability `>= 7.5`; CPU fallback is intentionally disabled.
- **Single-Node Laptop GPU Caveats**: Laptop GPUs (e.g., RTX 3060 Laptop 6 GB) share VRAM with the OS compositor and may throttle thermally during extended sweeps.
- **Explicitly Out of Scope in MVP**: Kubernetes, multi-node distributed inference, multi-model routing, user authentication/RBAC/billing, fine-tuning, RAG, custom web UI dashboard, and multi-tenancy (intended for trusted local/private network operation).
