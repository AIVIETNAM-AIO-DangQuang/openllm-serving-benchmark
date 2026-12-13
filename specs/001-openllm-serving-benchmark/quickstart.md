# Quickstart & Validation Guide: OpenLLM Serving & Benchmark

**Feature**: `001-openllm-serving-benchmark`  
**Date**: 2026-12-14  
**References**: [plan.md](./plan.md) | [data-model.md](./data-model.md) | [api-contract.md](./contracts/api-contract.md) | [benchmark-schema.md](./contracts/benchmark-schema.md)

---

## 1. Prerequisites

### A. Target Serving & Benchmark Machine (Verified: NVIDIA RTX 3060 Laptop GPU, 6 GB VRAM, SM 8.6)
- NVIDIA GPU with **Compute Capability ≥ 7.5** and **≥ 6 GB VRAM** (verified on RTX 3060 Laptop 6 GB, SM 8.6).
- Docker Engine + Docker Compose v2 + **NVIDIA Container Toolkit** configured (`docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi` succeeds).
- Python `3.11+` (for running the benchmark CLI & comparison tools locally against Dockerized services).
- Internet access on first boot (or pre-populated HuggingFace cache volume) to download `Qwen/Qwen2.5-1.5B-Instruct`.

### B. Development / CI Machine (Non-GPU or Incompatible GPU, e.g., Quadro P2000 SM 6.1)
- Python `3.11+` for coding, static checks (`ruff`, `mypy`), and full automated mocked `pytest` test suite (does **not** require running vLLM locally).

---

## 2. Automated Verification on Development Host (No GPU Required)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-bench.txt -r requirements-dev.txt

ruff check src tests
mypy src
pytest -v
```

**Expected Outcome**: All unit tests (including R-7 benchmark math with `< 10^-6` precision), mocked FastAPI ↔ vLLM integration tests (sync, SSE streaming, early disconnect, mid-stream error, timeouts, health vs readiness), and lint/type checks pass with 0 errors.

---

## 3. Configure & Launch Serving Stack (Target GPU Host)

### Step 1: Configure environment variables
```bash
cp .env.example .env
```
Review `.env` defaults validated for **RTX 3060 Laptop 6 GB**:
- `MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct`
- `VLLM_DTYPE=bfloat16`
- `VLLM_MAX_MODEL_LEN=4096`
- `VLLM_GPU_MEMORY_UTILIZATION=0.85`
- `VLLM_MAX_NUM_SEQS=16`
- `GATEWAY_PORT=8080`
- *(Optional)* `HF_TOKEN=` (leave empty for public Qwen2.5 weights).

### Step 2: Start core serving stack (or include monitoring profile)
```bash
# Core serving stack (vLLM + API Gateway)
docker compose up -d --build

# Or with Prometheus + Grafana observability
docker compose --profile monitoring up -d --build
```

---

## 4. End-to-End Functional Validation Scenarios

### Scenario 1: Cold Start — Health vs Readiness Separation (US1, US4)
Immediately after `docker compose up -d`:
```bash
curl -i http://localhost:8080/health
curl -i http://localhost:8080/ready
```
- **Expected while model loads**: `/health` returns `200 OK`; `/ready` returns `503 Service Unavailable` (`"upstream_status": "loading"`).
- **Expected once model finishes loading**: `/ready` returns `200 OK` (`"status": "ready"`).

### Scenario 2: Model Profile Inspection (US1)
```bash
curl -s http://localhost:8080/model
```
- **Expected**: `200 OK` with `model_id`, `status: "ready"`, `model_load_time_seconds`, and non-sensitive `serving_config` (confirm no secrets appear).

### Scenario 3: Synchronous Generation & Validation Guardrails (US2)
```bash
# Valid request
curl -s -X POST http://localhost:8080/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Explain TTFT in one sentence.","max_tokens":64,"temperature":0.2}'

# Invalid request (empty prompt / out-of-range max_tokens)
curl -i -X POST http://localhost:8080/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"   ","max_tokens":0}'
```
- **Expected**: Valid request returns `200 OK` with `generated_text`, `usage`, `finish_reason`, `request_id`, `latency_ms`. Invalid request returns `422` with structured `ErrorResponse` (`error_code: "VALIDATION_ERROR"`).

### Scenario 4: Streaming SSE & Early Disconnect Cleanup (US3)
```bash
# Full stream
curl -N -X POST http://localhost:8080/v1/generate/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Count from 1 to 10 slowly.","max_tokens":64,"temperature":0.0}'

# Early disconnect check (abort after 1s)
curl -N --max-time 1 -X POST http://localhost:8080/v1/generate/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Write a long essay about distributed systems.","max_tokens":512}'
```
- **Expected**: Normal stream emits incremental `event: token` frames followed by `event: done` with `usage`. After early disconnect, `curl -s http://localhost:8080/metrics | grep gateway_requests_in_flight` returns `0` and gateway logs record `client_disconnected`.

### Scenario 5: Metrics & Optional Monitoring Stack (US4)
```bash
curl -s http://localhost:8080/metrics
```
- If `--profile monitoring` is enabled: open Prometheus at `http://localhost:9090` (verify both `api-gateway` and `vllm` targets are `UP`) and Grafana at `http://localhost:3000`.

### Scenario 6: Concurrent Closed-Loop Benchmark & Comparison Report (US5, US6)
```bash
python -m src.benchmark.runner --config benchmarks/configs/rtx3060_c1_stream.yaml
python -m src.benchmark.runner --config benchmarks/configs/rtx3060_c4_stream.yaml
python -m src.benchmark.runner --config benchmarks/configs/rtx3060_c8_stream.yaml

python -m src.benchmark.compare \
  --inputs benchmarks/results/*_c1_*.json benchmarks/results/*_c4_*.json benchmarks/results/*_c8_*.json \
  --out-dir benchmarks/reports \
  --name rtx3060-concurrency-sweep
```
- **Expected**:
  - Three JSON files in `benchmarks/results/` containing `metadata`, `summary` (all 9 metrics, steady-state only), and `raw_records` (tagged `warmup` vs `steady_state`).
  - `benchmarks/reports/rtx3060-concurrency-sweep.md` and `.csv` comparing `C = 1, 4, 8` with hardware/model metadata, warm-up separation summary, and methodology/limitations disclosure.

---

## 5. Graceful Shutdown & Troubleshooting

### Shutdown
```bash
docker compose --profile monitoring down
# Keep hf_cache volume so subsequent startups skip re-downloading model weights.
```

### Troubleshooting (6 GB Laptop GPU Focus)
- **vLLM OOM at startup on RTX 3060 Laptop 6 GB**: Desktop apps/browsers on a laptop can reserve 0.5–1.5 GB VRAM. Lower `VLLM_GPU_MEMORY_UTILIZATION=0.75` and set `VLLM_ENFORCE_EAGER=true` in `.env`, or switch to `MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct-AWQ` with `VLLM_QUANTIZATION=awq_marlin`.
- **`vllm` exits immediately with CUDA/GPU not found**: Confirm NVIDIA Container Toolkit is installed and the laptop's NVIDIA RTX 3060 (not the AMD Radeon iGPU) is visible to Docker. Per spec, CPU fallback is intentionally disabled.
- **First startup takes several minutes**: `Qwen2.5-1.5B-Instruct` (~3.1 GB) is downloading into the persistent `hf_cache` volume; inspect progress via `docker compose logs -f vllm`.
- **Port conflict on `8080`**: Change `GATEWAY_PORT` in `.env` and restart Compose.
