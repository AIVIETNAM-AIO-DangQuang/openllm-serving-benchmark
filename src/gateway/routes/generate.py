"""Synchronous (POST /v1/generate) and SSE streaming (POST /v1/generate/stream) routes."""

from __future__ import annotations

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
from src.inference.base import InferenceClient, InferenceGenerationParams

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


@router.post("/v1/generate", response_model=GenerateResponse)
async def generate_text(payload: GenerateRequest, request: Request) -> GenerateResponse:
    """Validate runtime bounds and delegate synchronous text generation to InferenceClient."""
    settings = cast(Settings, request.app.state.settings)
    client = cast(InferenceClient, request.app.state.inference_client)
    request_id = get_request_id(request)

    params = _build_validated_params(payload, settings)
    result = await client.generate(params, request_id=request_id)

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


@router.post("/v1/generate/stream")
async def generate_text_stream(payload: GenerateRequest, request: Request) -> StreamingResponse:
    """Validate bounds, open upstream vLLM stream, and emit typed SSE frames."""
    settings = cast(Settings, request.app.state.settings)
    client = cast(InferenceClient, request.app.state.inference_client)
    request_id = get_request_id(request)

    params = _build_validated_params(payload, settings)
    stream = await client.open_stream(params, request_id=request_id)

    event_iterator = stream_sse_events(
        stream=stream,
        request=request,
        request_id=request_id,
        default_model=settings.model_name,
    )
    return StreamingResponse(
        event_iterator,
        media_type="text/event-stream",
        headers=SSE_RESPONSE_HEADERS,
    )
