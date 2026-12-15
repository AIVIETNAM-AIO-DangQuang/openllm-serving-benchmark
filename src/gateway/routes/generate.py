"""Synchronous (POST /v1/generate) and SSE streaming (POST /v1/generate/stream) routes."""

from __future__ import annotations

import time
from typing import cast

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from src.config.settings import Settings
from src.gateway.middleware import get_request_id
from src.gateway.schemas import (
    GenerateRequest,
    GenerateResponse,
    RuntimeValidationError,
    TokenUsage,
)
from src.gateway.streaming import SSE_RESPONSE_HEADERS, stream_sse_events
from src.inference.base import (
    InferenceClient,
    InferenceGenerationParams,
    ModelNotReadyError,
    UpstreamProtocolError,
    UpstreamTimeoutError,
    UpstreamUnavailableError,
)
from src.monitoring.metrics import GatewayMetrics

router = APIRouter(tags=["inference"])


def _build_validated_params(
    payload: GenerateRequest,
    settings: Settings,
) -> InferenceGenerationParams:
    resolved_max_tokens, bound_errors = payload.validate_runtime_bounds(settings)
    if bound_errors:
        raise RuntimeValidationError(bound_errors)
    return InferenceGenerationParams(
        prompt=payload.prompt,
        max_tokens=resolved_max_tokens,
        temperature=payload.temperature,
        top_p=payload.top_p,
        stop=payload.stop,
    )


def _classify_exception_for_metrics(exc: Exception) -> tuple[int, str, str | None]:
    if isinstance(exc, UpstreamTimeoutError):
        return 504, "timeout", "timeout"
    if isinstance(exc, ModelNotReadyError):
        return 503, "error", "unavailable"
    if isinstance(exc, UpstreamUnavailableError):
        return 502, "error", "unavailable"
    if isinstance(exc, UpstreamProtocolError):
        return 502, "error", "upstream_5xx"
    return 500, "error", None


@router.post("/v1/generate", response_model=GenerateResponse)
async def generate_text(payload: GenerateRequest, request: Request) -> GenerateResponse:
    """Validate runtime bounds and delegate synchronous text generation to InferenceClient."""
    settings = cast(Settings, request.app.state.settings)
    client = cast(InferenceClient, request.app.state.inference_client)
    metrics = cast(GatewayMetrics, request.app.state.metrics)
    request_id = get_request_id(request)

    params = _build_validated_params(payload, settings)
    start_s = time.perf_counter()
    metrics.inc_in_flight(endpoint="/v1/generate", stream=False)

    try:
        result = await client.generate(params, request_id=request_id)
    except Exception as exc:
        status_code, outcome, upstream_err = _classify_exception_for_metrics(exc)
        if upstream_err is not None:
            metrics.record_upstream_error(upstream_err)
        metrics.record_request(
            endpoint="/v1/generate",
            method="POST",
            status_code=status_code,
            stream=False,
            outcome=outcome,
            duration_seconds=max(0.0, time.perf_counter() - start_s),
        )
        raise
    else:
        metrics.record_request(
            endpoint="/v1/generate",
            method="POST",
            status_code=200,
            stream=False,
            outcome="success",
            duration_seconds=max(0.0, time.perf_counter() - start_s),
        )
        metrics.record_tokens(
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
        )
        return GenerateResponse(
            request_id=request_id,
            model=result.model,
            generated_text=result.generated_text,
            finish_reason=result.finish_reason,
            usage=TokenUsage(
                prompt_tokens=result.usage.prompt_tokens,
                completion_tokens=result.usage.completion_tokens,
                total_tokens=result.usage.total_tokens,
            ),
            latency_ms=result.latency_ms,
        )
    finally:
        metrics.dec_in_flight(endpoint="/v1/generate", stream=False)


@router.post("/v1/generate/stream")
async def generate_text_stream(payload: GenerateRequest, request: Request) -> StreamingResponse:
    """Validate bounds, open upstream vLLM stream, and emit typed SSE frames."""
    settings = cast(Settings, request.app.state.settings)
    client = cast(InferenceClient, request.app.state.inference_client)
    metrics = cast(GatewayMetrics, request.app.state.metrics)
    request_id = get_request_id(request)

    params = _build_validated_params(payload, settings)
    start_s = time.perf_counter()
    metrics.inc_in_flight(endpoint="/v1/generate/stream", stream=True)

    try:
        stream = await client.open_stream(params, request_id=request_id)
    except Exception as exc:
        status_code, outcome, upstream_err = _classify_exception_for_metrics(exc)
        if upstream_err is not None:
            metrics.record_upstream_error(upstream_err)
        metrics.record_request(
            endpoint="/v1/generate/stream",
            method="POST",
            status_code=status_code,
            stream=True,
            outcome=outcome,
            duration_seconds=max(0.0, time.perf_counter() - start_s),
        )
        metrics.dec_in_flight(endpoint="/v1/generate/stream", stream=True)
        raise

    event_iterator = stream_sse_events(
        stream=stream,
        request=request,
        request_id=request_id,
        default_model=settings.model_name,
        metrics=metrics,
        started_s=start_s,
        in_flight_tracked=True,
    )
    return StreamingResponse(
        event_iterator,
        media_type="text/event-stream",
        headers=SSE_RESPONSE_HEADERS,
    )
