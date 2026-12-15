# ADR-003: Typed SSE Streaming Protocol & Early Client Disconnect Propagation

- **Status**: Accepted
- **Date**: 2026-12-14

## Context

Streaming token delivery is essential for low perceived latency and measuring TTFT/ITL. Once HTTP `200 text/event-stream` headers are flushed, HTTP status codes cannot be changed if an upstream error or timeout occurs mid-stream, and aborted clients can leak GPU compute if upstream sockets remain open.

## Decision

1. Open the upstream vLLM HTTP stream (`VLLMHttpClient.open_stream`) and verify HTTP `200` *before* returning FastAPI's `StreamingResponse`, preserving standard JSON `400`/`422`/`502`/`503`/`504` responses for pre-stream errors.
2. Emit named SSE events (`event: token`, `event: done`, `event: error`) carrying structured JSON payloads with `X-Accel-Buffering: no`.
3. Check `request.is_disconnected()` and close the upstream `httpx` stream inside a `finally` block so vLLM receives immediate TCP closure and aborts GPU sequence generation.

## Consequences & Trade-offs

- **Pros**: Unambiguous TTFT boundary (first non-empty `event: token`), structured mid-stream error handling, and verified zero orphaned `in_flight` requests on disconnect.
- **Cons**: Slightly more complex adapter lifecycle (`open_stream` + `aclose`) compared to a plain async generator.
