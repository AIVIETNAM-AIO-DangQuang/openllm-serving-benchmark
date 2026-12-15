# ADR-002: Custom External REST Contract + Internal vLLM OpenAI-Compatible Adapter

- **Status**: Accepted
- **Date**: 2026-12-14

## Context

The platform requires a minimal, strictly validated external REST contract (`POST /v1/generate`, `POST /v1/generate/stream`, `GET /model`, `GET /health`, `GET /ready`, `GET /metrics`) with unified sanitized error envelopes, while avoiding duplicating tokenization, ChatML templates, KV-cache management, or continuous batching in FastAPI.

## Decision

Expose the custom REST/SSE API externally while communicating internally with vLLM's native OpenAI-compatible HTTP server (`POST /v1/chat/completions`, `GET /health`, `GET /v1/models`) through an isolated `InferenceClient` Protocol (`src/inference/base.py`) implemented by `VLLMHttpClient` (`src/inference/vllm_client.py`). External `prompt` is wrapped into `messages: [{"role": "user", "content": prompt}]` with `stream_options={"include_usage": true}` on streaming requests.

## Consequences & Trade-offs

- **Pros**: Reuses Qwen2.5-1.5B-Instruct's official ChatML template and exact upstream token counting inside vLLM; preserves backend substitutability via `InferenceClient`; simplifies mocking in `pytest` via `respx`.
- **Cons**: External clients cannot directly plug in unmodified OpenAI SDKs without a thin client wrapper (explicitly deferred outside MVP).
