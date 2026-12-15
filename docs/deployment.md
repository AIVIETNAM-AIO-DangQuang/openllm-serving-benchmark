# Deployment, Operations & Troubleshooting Guide

This guide covers end-to-end deployment, cold-start monitoring, graceful shutdown, and 6 GB laptop GPU troubleshooting for **OpenLLM Serving & Benchmark**.

---

## 1. Prerequisites

### Target GPU Host (Verified: NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM, SM 8.6)
- NVIDIA GPU with **Compute Capability >= 7.5** and **>= 6 GB VRAM** (see [gpu-compatibility.md](./gpu-compatibility.md)).
- Recent NVIDIA GPU driver (`nvidia-smi` reports the discrete NVIDIA GPU).
- **Docker Engine + Docker Compose v2**:
  - **Windows 11**: WSL 2 (Ubuntu) + Docker Desktop with WSL 2 backend enabled.
  - **Ubuntu Linux**: Docker Engine + NVIDIA Container Toolkit (`nvidia-ctk runtime configure --runtime=docker`).
- Verify GPU access from Docker:
  ```bash
  docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
  ```
- Python `3.11+` (for running verification and benchmark CLIs on the host).

---

## 2. Environment Configuration

Copy the template and review values (never commit `.env` or real secrets):

```bash
cp .env.example .env
```

Key defaults validated for **RTX 3060 Laptop 6 GB**:
- `MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct`
- `VLLM_DTYPE=bfloat16` *(change to `float16` on Turing SM 7.5 GPUs such as T4 / RTX 20xx)*
- `VLLM_MAX_MODEL_LEN=4096`
- `VLLM_GPU_MEMORY_UTILIZATION=0.85`
- `VLLM_MAX_NUM_SEQS=16`
- `GATEWAY_PORT=8080`
- `GPU_DEVICE_NAME=` *(optional display label for `GET /model`; leave empty for automatic `nvidia-smi` detection in benchmarks)*
- `HF_TOKEN=` *(optional; required only for gated HuggingFace models, passed solely to `vllm`)*

---

## 3. Starting & Stopping the Stack

### Core Serving Stack (`vllm` + `api-gateway`)
```bash
docker compose --env-file .env up -d --build
```

### Full Stack with Monitoring (`vllm` + `api-gateway` + `prometheus` + optional `grafana`)
```bash
docker compose --env-file .env --profile monitoring up -d --build
```

### Automated Lifecycle Verification
```bash
python scripts/verify_compose.py --env-file .env --wait-ready-seconds 300
```

### Observing Cold Start vs Readiness
- Immediately after `up -d`:
  - `GET http://localhost:8080/health` returns **`200 OK`** (API Gateway is alive).
  - `GET http://localhost:8080/ready` returns **`503 Service Unavailable`** while vLLM downloads/loads model weights.
- Follow model loading progress:
  ```bash
  docker compose logs -f vllm
  ```
- Once vLLM finishes loading:
  - `GET http://localhost:8080/ready` returns **`200 OK`**.
  - `GET http://localhost:8080/model` shows `"status": "ready"` and cold-start `model_load_time_seconds`.

### Graceful Shutdown (Preserving Model Cache)
```bash
docker compose --profile monitoring down
```
The named volume `hf_cache` persists downloaded weights (~3.1 GB) so subsequent restarts skip re-downloading. To remove cached model weights completely: `docker compose --profile monitoring down -v`.

---

## 4. Troubleshooting (6 GB Laptop GPU & Common Issues)

| Symptom | Likely Cause | Resolution |
|---------|--------------|------------|
| `vllm` exits with CUDA OOM at startup | Laptop OS/browser reserves 0.5–1.5 GB VRAM | Close GPU-heavy apps; set `VLLM_GPU_MEMORY_UTILIZATION=0.75` and `VLLM_ENFORCE_EAGER=true` in `.env`. If still tight, switch to `MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct-AWQ`, `VLLM_DTYPE=float16`, `VLLM_QUANTIZATION=awq_marlin`. |
| `vllm` exits with GPU/CUDA unavailable | Missing NVIDIA Container Toolkit or unsupported GPU (e.g., Pascal SM 6.1) | Verify `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`. CPU fallback is intentionally disabled (`FR-012`). |
| `GET /ready` stays `503` for 2–3 minutes on first boot | First-time download of ~3.1 GB model weights into `hf_cache` | Monitor `docker compose logs -f vllm`; wait for `Uvicorn running on http://0.0.0.0:8000`. |
| Port `8080` already in use | Another process bound to port `8080` | Set `GATEWAY_PORT=8081` in `.env` and restart Compose. |
| Benchmark latency degrades mid-sweep on laptop | Laptop GPU thermal throttling during sustained load | Ensure laptop is plugged in on performance power mode with adequate ventilation, and note thermal caveats in comparison reports. |
