"""Separated liveness (GET /health), readiness (GET /ready), and metrics (GET /metrics) routes."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import cast

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from src.gateway.schemas import HealthResponse, ReadinessResponse
from src.inference.base import InferenceClient
from src.monitoring.metrics import GatewayMetrics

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
    metrics = cast(GatewayMetrics, request.app.state.metrics)
    state = await client.check_readiness()
    metrics.set_model_ready(ready=state.ready)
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


@router.get("/metrics")
async def get_metrics(request: Request) -> Response:
    """Expose Gateway Prometheus operational metrics in standard text exposition format."""
    metrics = cast(GatewayMetrics, request.app.state.metrics)
    payload, content_type = metrics.render_prometheus()
    return Response(content=payload, media_type=content_type)
