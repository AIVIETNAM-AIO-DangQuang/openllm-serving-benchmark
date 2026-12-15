"""Separated liveness (GET /health) and upstream readiness (GET /ready) routes."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import cast

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from src.gateway.schemas import HealthResponse, ReadinessResponse
from src.inference.base import InferenceClient

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def get_health() -> HealthResponse:
    """Gateway process liveness check; never calls the upstream inference backend."""
    return HealthResponse(
        status="ok",
        service="openllm-api-gateway",
        timestamp=datetime.now(UTC),
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse}},
)
async def get_readiness(request: Request) -> JSONResponse:
    """Probe upstream inference server and configured model readiness."""
    client = cast(InferenceClient, request.app.state.inference_client)
    state = await client.check_readiness()
    payload = ReadinessResponse(
        status="ready" if state.ready else "not_ready",
        model_id=state.model_id,
        upstream_status=state.upstream_status,
        reason=state.reason,
        timestamp=datetime.now(UTC),
    )
    return JSONResponse(
        status_code=200 if state.ready else 503,
        content=payload.model_dump(mode="json"),
    )
