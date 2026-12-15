"""Server-Sent Events (SSE) formatting and disconnect-safe streaming generator."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Literal

from pydantic import BaseModel
from starlette.requests import Request

from src.gateway.schemas import ErrorCode, ErrorResponse, SSEDoneEvent, SSETokenEvent, TokenUsage
from src.inference.base import (
    FinishReason,
    InferenceError,
    InferenceStream,
    ModelNotReadyError,
    UpstreamProtocolError,
    UpstreamTimeoutError,
    UpstreamUnavailableError,
)
from src.monitoring.logging import get_logger
from src.monitoring.metrics import GatewayMetrics

SSEEventName = Literal["token", "done", "error"]

SSE_RESPONSE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def format_sse_event(event: SSEEventName, payload: BaseModel) -> str:
    """Serialize a typed Pydantic model into a canonical SSE frame per api-contract.md §2.2."""
    data = payload.model_dump_json()
    return f"event: {event}\ndata: {data}\n\n"


def _map_mid_stream_error(exc: Exception) -> tuple[ErrorCode, str, str]:
    if isinstance(exc, UpstreamTimeoutError):
        return "UPSTREAM_TIMEOUT", exc.message, "timeout"
    if isinstance(exc, ModelNotReadyError):
        return "MODEL_NOT_READY", exc.message, "unavailable"
    if isinstance(exc, UpstreamUnavailableError):
        return "STREAM_INTERRUPTED", exc.message, "stream_error"
    if isinstance(exc, UpstreamProtocolError):
        return "UPSTREAM_ERROR", exc.message, "stream_error"
    if isinstance(exc, InferenceError):
        return "UPSTREAM_ERROR", exc.message, "stream_error"
    return "INTERNAL_ERROR", "An internal gateway error occurred during streaming.", "stream_error"


async def stream_sse_events(
    *,
    stream: InferenceStream,
    request: Request,
    request_id: str,
    default_model: str,
    metrics: GatewayMetrics | None = None,
    started_s: float | None = None,
    in_flight_tracked: bool = False,
) -> AsyncIterator[str]:
    """Yield incremental SSE frames, emitting `done` or sanitized `error`, and cleanup on abort."""
    logger = get_logger("openllm.gateway.streaming")
    start_s = started_s if started_s is not None else time.perf_counter()
    chunk_index = 0
    ttft_recorded = False
    served_model = default_model
    finish_reason: FinishReason = "unknown"
    usage = TokenUsage()
    outcome = "client_disconnected"

    try:
        async for chunk in stream:
            if await request.is_disconnected():
                logger.info(
                    "client_disconnected",
                    request_id=request_id,
                    chunks_emitted=chunk_index,
                )
                return

            if chunk.model:
                served_model = chunk.model
            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason
            if chunk.usage is not None:
                usage = TokenUsage(
                    prompt_tokens=chunk.usage.prompt_tokens,
                    completion_tokens=chunk.usage.completion_tokens,
                    total_tokens=chunk.usage.total_tokens,
                )

            if chunk.delta:
                if not ttft_recorded:
                    ttft_recorded = True
                    if metrics is not None:
                        metrics.observe_ttft(time.perf_counter() - start_s)
                token_event = SSETokenEvent(
                    request_id=request_id,
                    index=chunk_index,
                    delta=chunk.delta,
                )
                chunk_index += 1
                yield format_sse_event("token", token_event)

        if await request.is_disconnected():
            logger.info(
                "client_disconnected",
                request_id=request_id,
                chunks_emitted=chunk_index,
            )
            return

        duration_s = max(0.0, time.perf_counter() - start_s)
        latency_ms = round(duration_s * 1000.0, 3)
        done_event = SSEDoneEvent(
            request_id=request_id,
            model=served_model,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency_ms,
        )
        outcome = "success"
        if metrics is not None:
            metrics.record_tokens(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
            )
        logger.info(
            "stream_generation_completed",
            request_id=request_id,
            model=served_model,
            chunks_emitted=chunk_index,
            finish_reason=finish_reason,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            latency_ms=latency_ms,
        )
        yield format_sse_event("done", done_event)
    except asyncio.CancelledError:
        outcome = "client_disconnected"
        logger.info(
            "client_disconnected",
            request_id=request_id,
            chunks_emitted=chunk_index,
            reason="cancelled",
        )
        raise
    except Exception as exc:
        error_code, safe_message, metric_err_type = _map_mid_stream_error(exc)
        outcome = "timeout" if error_code == "UPSTREAM_TIMEOUT" else "error"
        if metrics is not None:
            metrics.record_upstream_error(metric_err_type)
        logger.error(
            "mid_stream_error",
            request_id=request_id,
            error_code=error_code,
            error_class=type(exc).__name__,
            chunks_emitted=chunk_index,
        )
        error_event = ErrorResponse(
            error_code=error_code,
            message=safe_message,
            request_id=request_id,
            details=None,
        )
        yield format_sse_event("error", error_event)
    finally:
        if metrics is not None:
            metrics.record_request(
                endpoint="/v1/generate/stream",
                method="POST",
                status_code=200,
                stream=True,
                outcome=outcome,
                duration_seconds=max(0.0, time.perf_counter() - start_s),
            )
            if in_flight_tracked:
                metrics.dec_in_flight(endpoint="/v1/generate/stream", stream=True)
        await stream.aclose()
