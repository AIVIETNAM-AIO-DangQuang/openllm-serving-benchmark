# ADR-001: Decoupled Two-Container Serving Architecture (FastAPI Gateway <-> vLLM)

- **Status**: Accepted
- **Date**: 2026-12-14

## Context

Serving open-source LLMs with Python web frameworks often tempts developers to embed the inference engine directly inside the FastAPI process. On a 6 GB GPU (RTX 3060 Laptop), multi-worker FastAPI processes would duplicate model weights and immediately trigger CUDA OOM, while engine crashes would bring down API health endpoints.

## Decision

Run `api-gateway` (FastAPI + single async Uvicorn worker on `python:3.11.9-slim`) and `vllm` (`vllm/vllm-openai:v0.7.3` with NVIDIA GPU reservation) as two separate Docker Compose containers communicating over an isolated internal bridge network (`openllm-net`).

## Consequences & Trade-offs

- **Pros**: Independent `/health` (200) vs `/ready` (503) lifecycle during cold starts or GPU OOM; zero model loading inside FastAPI workers; fast CPU-only CI testing (`pytest`) without CUDA drivers; small gateway image.
- **Cons**: Adds one local Docker loopback hop (~1-3 ms) between FastAPI and vLLM.
