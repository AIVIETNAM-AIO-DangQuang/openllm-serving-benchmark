"""Unit tests for SSE event wire formatting and disconnect-aware stream wrapper."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import cast

import pytest
from starlette.requests import Request

from src.gateway.schemas import ErrorResponse, SSEDoneEvent, SSETokenEvent, TokenUsage
from src.gateway.streaming import format_sse_event, stream_sse_events
from src.inference.base import InferenceStreamChunk, InferenceTokenUsage


class _FakeRequest:
    def __init__(self, *, disconnect_after_checks: int | None = None) -> None:
        self._checks = 0
        self._disconnect_after = disconnect_after_checks

    async def is_disconnected(self) -> bool:
        self._checks += 1
        return self._disconnect_after is not None and self._checks >= self._disconnect_after


class _FakeStream:
    def __init__(self, chunks: list[InferenceStreamChunk]) -> None:
        self._chunks = chunks
        self.closed = False

    def __aiter__(self) -> AsyncIterator[InferenceStreamChunk]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[InferenceStreamChunk]:
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.unit
def test_format_sse_event_token_done_and_error_frames() -> None:
    token_frame = format_sse_event(
        "token",
        SSETokenEvent(request_id="req-1", index=0, delta="Hello"),
    )
    assert token_frame.startswith("event: token\ndata: ")
    assert token_frame.endswith("\n\n")
    token_payload = json.loads(token_frame.splitlines()[1].removeprefix("data: "))
    assert token_payload == {"request_id": "req-1", "index": 0, "delta": "Hello"}

    done_frame = format_sse_event(
        "done",
        SSEDoneEvent(
            request_id="req-1",
            model="Qwen/Qwen2.5-1.5B-Instruct",
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            latency_ms=123.4,
        ),
    )
    assert done_frame.startswith("event: done\ndata: ")
    assert done_frame.endswith("\n\n")
    done_payload = json.loads(done_frame.splitlines()[1].removeprefix("data: "))
    assert done_payload["finish_reason"] == "stop"
    assert done_payload["usage"]["total_tokens"] == 15

    error_frame = format_sse_event(
        "error",
        ErrorResponse(
            error_code="UPSTREAM_TIMEOUT",
            message="Inference backend timed out during streaming generation.",
            request_id="req-1",
            details=None,
        ),
    )
    assert error_frame.startswith("event: error\ndata: ")
    assert error_frame.endswith("\n\n")
    error_payload = json.loads(error_frame.splitlines()[1].removeprefix("data: "))
    assert error_payload["error_code"] == "UPSTREAM_TIMEOUT"


@pytest.mark.unit
async def test_stream_sse_events_stops_and_closes_upstream_on_client_disconnect() -> None:
    fake_stream = _FakeStream(
        [
            InferenceStreamChunk(delta="first"),
            InferenceStreamChunk(delta="second"),
            InferenceStreamChunk(
                delta="third",
                finish_reason="stop",
                usage=InferenceTokenUsage(prompt_tokens=5, completion_tokens=3, total_tokens=8),
            ),
        ]
    )
    fake_request = _FakeRequest(disconnect_after_checks=2)

    frames = [
        frame
        async for frame in stream_sse_events(
            stream=fake_stream,
            request=cast(Request, fake_request),
            request_id="req-disc",
            default_model="Qwen/Qwen2.5-1.5B-Instruct",
        )
    ]

    assert len(frames) == 1
    assert "event: token" in frames[0]
    assert "first" in frames[0]
    assert fake_stream.closed is True
