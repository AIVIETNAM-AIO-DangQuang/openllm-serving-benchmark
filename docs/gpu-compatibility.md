# GPU Compatibility & VRAM Sizing Guide

This document defines the verified GPU hardware requirements, VRAM calculations, and failure boundaries for running **vLLM** with **OpenLLM Serving & Benchmark**.

---

## 1. Hard Requirements (GPU-Only MVP Policy)

Per the approved specification (`FR-012`), live model serving is **GPU-only and fail-fast**:

- **Minimum NVIDIA Compute Capability**: **SM 7.5** (Turing or newer, e.g., T4, RTX 20xx/30xx/40xx, L4, A10G, A100, H100).
- **Minimum Recommended VRAM**: **6 GB (6144 MiB)** for `Qwen/Qwen2.5-1.5B-Instruct` with bounded context length.
- **No Silent CPU Fallback**: If no compatible NVIDIA GPU is detected or NVIDIA Container Toolkit is misconfigured, the inference server MUST fail fast on startup and the API Gateway MUST report `GET /ready -> 503`.
- **Precision Rules**:
  - `VLLM_DTYPE=bfloat16`: Requires **Ampere or newer (SM >= 8.0)**.
  - `VLLM_DTYPE=float16`: Use on Turing GPUs (**SM 7.5**, e.g., NVIDIA T4).
  - **FP8 quantization**: Requires **Ada Lovelace / Hopper (SM >= 8.9)** — **do NOT enable FP8 on RTX 3060 (SM 8.6)**.

---

## 2. Verified Hardware Matrix

| Host Role | GPU Model | Architecture / SM | VRAM | vLLM Status | Notes |
|-----------|-----------|-------------------|------|-------------|-------|
| **Target Serving & Benchmark Host** | **NVIDIA GeForce RTX 3060 Laptop GPU** | Ampere (GA106), **SM 8.6** | **6 GB (6144 MiB)** | **Supported** | Native `bfloat16`, FlashAttention-2, and AWQ INT4 Marlin. Must target NVIDIA dGPU (not integrated AMD Radeon iGPU). |
| **Local Development Host** | **NVIDIA Quadro P2000** | Pascal (GP106), **SM 6.1** | **5 GB (5120 MiB)** | **Unsupported** | Official `vllm/vllm-openai` drops `sm_61` binaries; use strictly for coding, `ruff`, `mypy`, and mocked `pytest` suites. |

---

## 3. VRAM Budget Math: `Qwen/Qwen2.5-1.5B-Instruct` on RTX 3060 Laptop (6 GB)

Model architecture parameters (`config.json`):
- Total parameters: `~1.54B`
- `num_hidden_layers`: `28`
- `hidden_size`: `1536`
- `num_attention_heads`: `12` (`head_dim = 128`)
- `num_key_value_heads`: `2` (Grouped-Query Attention — GQA)

### Memory Breakdown (`VLLM_DTYPE=bfloat16`, 2 bytes/param)

1. **Model Weights**:
   `1.54e9 * 2 bytes ≈ 3.08 GB`
2. **KV Cache per Token**:
   `28 layers * 2 (K & V) * 2 KV heads * 128 head_dim * 2 bytes = 28,672 bytes ≈ 28 KB/token`
3. **vLLM Runtime + CUDA Context + CUDA Graph Overhead**:
   `~0.9–1.2 GB`
4. **Validated Budget (`VLLM_GPU_MEMORY_UTILIZATION=0.85`)**:
   - Budgeted VRAM: `6.0 GB * 0.85 ≈ 5.10 GB` (leaves `~0.90 GB` headroom for laptop OS/display compositor)
   - Remaining KV cache pool: `5.10 - 3.08 - 1.00 ≈ 1.02 GB`
   - Token capacity in KV cache: `~38,000 tokens`

### Concurrency Headroom (`--max-model-len 4096`, `--max-num-seqs 16`)

For typical benchmark workloads (`~256–512` prompt tokens + `~128–256` output tokens = `~768` tokens/request):
- `C = 1`: `~21 MB` KV cache
- `C = 4`: `~86 MB` KV cache
- `C = 8`: `~172 MB` KV cache
- `C = 16`: `~344 MB` KV cache

Leaving Qwen2.5's default `32768` context length uncapped will cause KV-cache allocation OOM on a 6 GB GPU; therefore `VLLM_MAX_MODEL_LEN=4096` is enforced by default in `.env.example`.

---

## 4. Laptop 6 GB VRAM Contingencies

Laptop hosts running a desktop GUI / browser may reserve `0.5–1.5 GB` of VRAM on the discrete GPU. If vLLM fails with CUDA OOM at startup:

1. **First fallback (keep BF16 weights, reduce overhead)**:
   ```env
   VLLM_GPU_MEMORY_UTILIZATION=0.75
   VLLM_ENFORCE_EAGER=true
   ```
   (`--enforce-eager` eliminates `~0.4–0.7 GB` of CUDA graph capture memory at a modest per-token latency cost.)

2. **Second fallback (INT4 quantization with Marlin kernel on SM 8.6)**:
   ```env
   MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct-AWQ
   VLLM_DTYPE=float16
   VLLM_QUANTIZATION=awq_marlin
   VLLM_GPU_MEMORY_UTILIZATION=0.80
   ```
   Reduces model weight footprint from `~3.08 GB` to `~1.1 GB`, freeing `> 2.5 GB` for KV cache.

---

## 5. Pre-Flight CLI Validation

Inspect the exact vLLM flags generated from `.env` and validate compatibility programmatically:

```bash
python -m src.inference.vllm_args
python scripts/verify_vllm.py --base-url http://localhost:8000 --wait-ready-seconds 120
```
