"""Pure ASGI middleware for X-Request-ID correlation and structured access logging."""

from __future__ import annotations

import re
import time
import uuid
from typing import Any

from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.monitoring.logging import bind_request_context, clear_request_context, get_logger

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def get_request_id(request: Request) -> str:
    """Return the middleware-bound request_id or generate a fallback UUID."""
    raw = getattr(request.state, "request_id", None)
    if isinstance(raw, str) and raw:
        return raw
    return str(uuid.uuid4())


def sanitize_request_id(raw_value: str | None) -> str:
    """Return a sanitized client X-Request-ID or generate a fresh UUIDv4."""
    if raw_value is not None:
        candidate = raw_value.strip()
        if _REQUEST_ID_PATTERN.fullmatch(candidate):
            return candidate
    return str(uuid.uuid4())


def _extract_header(headers: list[tuple[bytes, bytes]], name: bytes) -> str | None:
    target = name.lower()
    for key, value in headers:
        if key.lower() == target:
            return value.decode("latin-1")
    return None


class RequestContextMiddleware:
    """Streaming-safe ASGI middleware attaching request_id and emitting JSON access logs."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self._logger = get_logger("openllm.gateway.http")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers", []))
        request_id = sanitize_request_id(_extract_header(raw_headers, b"x-request-id"))

        state: dict[str, Any] = scope.setdefault("state", {})
        state["request_id"] = request_id

        method = str(scope.get("method", "UNKNOWN"))
        path = str(scope.get("path", ""))
        start_s = time.perf_counter()
        status_code = 500

        bind_request_context(request_id=request_id)

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                headers: list[tuple[bytes, bytes]] = [
                    (k, v) for k, v in message.get("headers", []) if k.lower() != b"x-request-id"
                ]
                headers.append((b"x-request-id", request_id.encode("ascii")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            duration_ms = round((time.perf_counter() - start_s) * 1000.0, 3)
            self._logger.info(
                "http_request_completed",
                method=method,
                path=path,
                status_code=status_code,
                duration_ms=duration_ms,
            )
            clear_request_context()
