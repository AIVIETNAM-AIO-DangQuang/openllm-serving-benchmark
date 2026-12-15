"""FastAPI application factory, lifecycle management, and unified sanitized error handlers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.config.settings import Settings, load_settings
from src.gateway.middleware import RequestContextMiddleware, get_request_id
from src.gateway.routes import generate, health, model
from src.gateway.schemas import (
    ErrorCode,
    ErrorResponse,
    FieldValidationError,
    RuntimeValidationError,
)
from src.inference.base import (
    InferenceClient,
    ModelNotReadyError,
    UpstreamProtocolError,
    UpstreamTimeoutError,
    UpstreamUnavailableError,
)
from src.inference.vllm_client import VLLMHttpClient
from src.monitoring.logging import configure_logging, get_logger
from src.monitoring.metrics import GatewayMetrics


def build_error_response(
    *,
    status_code: int,
    error_code: ErrorCode,
    message: str,
    request_id: str,
    details: list[FieldValidationError] | None = None,
) -> JSONResponse:
    """Serialize a sanitized ErrorResponse JSON payload with X-Request-ID header."""
    payload = ErrorResponse(
        error_code=error_code,
        message=message,
        request_id=request_id,
        details=details,
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(mode="json"),
        headers={"X-Request-ID": request_id},
    )


def _format_validation_field(loc: tuple[Any, ...]) -> str:
    parts = [str(part) for part in loc if part not in {"body", "query", "path"}]
    return ".".join(parts) if parts else "body"


def create_app(
    settings: Settings | None = None,
    inference_client: InferenceClient | None = None,
) -> FastAPI:
    """Build and configure the FastAPI API Gateway instance."""
    app_settings = settings if settings is not None else load_settings()
    configure_logging(app_settings.log_level)
    logger = get_logger("openllm.gateway.app")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client: InferenceClient = (
            inference_client if inference_client is not None else VLLMHttpClient(app_settings)
        )
        owns_client = inference_client is None
        app.state.settings = app_settings
        app.state.inference_client = client
        logger.info(
            "gateway_started",
            model_name=app_settings.model_name,
            gateway_port=app_settings.gateway_port,
        )
        try:
            yield
        finally:
            if owns_client:
                await client.aclose()
            logger.info("gateway_stopped")

    app = FastAPI(
        title="OpenLLM Serving & Benchmark API Gateway",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    app.state.metrics = GatewayMetrics()
    if inference_client is not None:
        app.state.inference_client = inference_client

    app.add_middleware(RequestContextMiddleware)

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        request_id = get_request_id(request)
        raw_errors = exc.errors()
        is_json_decode = any(err.get("type") == "json_invalid" for err in raw_errors)
        if is_json_decode:
            return build_error_response(
                status_code=400,
                error_code="VALIDATION_ERROR",
                message="Request body is not valid JSON.",
                request_id=request_id,
                details=[FieldValidationError(field="body", reason="invalid JSON syntax")],
            )

        details = [
            FieldValidationError(
                field=_format_validation_field(tuple(err.get("loc", ()))),
                reason=str(err.get("msg", "invalid value")),
            )
            for err in raw_errors
        ]
        return build_error_response(
            status_code=422,
            error_code="VALIDATION_ERROR",
            message="Request payload failed validation.",
            request_id=request_id,
            details=details,
        )

    @app.exception_handler(RuntimeValidationError)
    async def handle_runtime_validation_error(
        request: Request,
        exc: RuntimeValidationError,
    ) -> JSONResponse:
        request_id = get_request_id(request)
        return build_error_response(
            status_code=422,
            error_code="VALIDATION_ERROR",
            message="Request payload exceeded configured limits.",
            request_id=request_id,
            details=exc.details,
        )

    @app.exception_handler(ModelNotReadyError)
    async def handle_model_not_ready(request: Request, exc: ModelNotReadyError) -> JSONResponse:
        return build_error_response(
            status_code=503,
            error_code="MODEL_NOT_READY",
            message=exc.message,
            request_id=get_request_id(request),
        )

    @app.exception_handler(UpstreamUnavailableError)
    async def handle_upstream_unavailable(
        request: Request,
        exc: UpstreamUnavailableError,
    ) -> JSONResponse:
        return build_error_response(
            status_code=502,
            error_code="UPSTREAM_UNAVAILABLE",
            message=exc.message,
            request_id=get_request_id(request),
        )

    @app.exception_handler(UpstreamTimeoutError)
    async def handle_upstream_timeout(request: Request, exc: UpstreamTimeoutError) -> JSONResponse:
        return build_error_response(
            status_code=504,
            error_code="UPSTREAM_TIMEOUT",
            message=exc.message,
            request_id=get_request_id(request),
        )

    @app.exception_handler(UpstreamProtocolError)
    async def handle_upstream_protocol(
        request: Request,
        exc: UpstreamProtocolError,
    ) -> JSONResponse:
        return build_error_response(
            status_code=502,
            error_code="UPSTREAM_ERROR",
            message=exc.message,
            request_id=get_request_id(request),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
        request_id = get_request_id(request)
        logger.exception("unhandled_gateway_exception", request_id=request_id)
        return build_error_response(
            status_code=500,
            error_code="INTERNAL_ERROR",
            message="An internal gateway error occurred.",
            request_id=request_id,
        )

    app.include_router(health.router)
    app.include_router(model.router)
    app.include_router(generate.router)
    return app
