"""Synchronous text generation route (POST /v1/generate)."""

from __future__ import annotations

from typing import cast

from fastapi import APIRouter, Request

from src.config.settings import Settings
from src.gateway.middleware import get_request_id
from src.gateway.schemas import (
    GenerateRequest,
    GenerateResponse,
    RuntimeValidationError,
    TokenUsage,
)
from src.inference.base import InferenceClient, InferenceGenerationParams

router = APIRouter(tags=["inference"])


@router.post("/v1/generate", response_model=GenerateResponse)
async def generate_text(payload: GenerateRequest, request: Request) -> GenerateResponse:
    """Validate runtime bounds and delegate synchronous text generation to InferenceClient."""
    settings = cast(Settings, request.app.state.settings)
    client = cast(InferenceClient, request.app.state.inference_client)
    request_id = get_request_id(request)

    resolved_max_tokens, bound_errors = payload.validate_runtime_bounds(settings)
    if bound_errors:
        raise RuntimeValidationError(bound_errors)

    params = InferenceGenerationParams(
        prompt=payload.prompt,
        max_tokens=resolved_max_tokens,
        temperature=payload.temperature,
        top_p=payload.top_p,
        stop=payload.stop,
    )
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
