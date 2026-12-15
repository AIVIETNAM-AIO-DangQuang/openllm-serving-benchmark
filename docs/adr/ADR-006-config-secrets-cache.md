# ADR-006: Fail-Fast Configuration, Secret Isolation & Persistent Model Cache

- **Status**: Accepted
- **Date**: 2026-12-14

## Context

LLM serving deployments rely on sensitive tokens (`HF_TOKEN` for gated HuggingFace repos), multi-gigabyte model downloads, and tight hardware-specific VRAM limits (`--max-model-len`, `--gpu-memory-utilization`) that fail unpredictably if misconfigured.

## Decision

Centralize configuration in typed Pydantic `BaseSettings` (`src/config/settings.py`) with cross-field fail-fast validation on startup, maintain a secret-free `.env.example` validated by unit tests, pass `HF_TOKEN` exclusively to the `vllm` container (never to `api-gateway`, `/model`, or logs via `SecretStr` + `structlog` redaction), and persist downloaded weights in a Docker named volume (`hf_cache:/root/.cache/huggingface`).

## Consequences & Trade-offs

- **Pros**: Eliminates secret leakage in API responses, logs, and Docker images; avoids re-downloading ~3.1 GB model weights across restarts; catches invalid bounds before boot.
- **Cons**: Operators must manage a local `.env` file (copied from `.env.example`) on each deployment host.
