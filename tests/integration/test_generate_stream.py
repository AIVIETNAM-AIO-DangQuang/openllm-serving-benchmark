"""Integration tests for POST /v1/generate/stream (SSE tokens, done, errors, disconnect)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from src.config.settings import Settings
from src.gateway.app import create_app
from src.inference.base import (
    InferenceGenerationParams,
    InferenceGenerationResult,
    InferenceStream,
    InferenceStreamChunk,
    InferenceTokenUsage,
    ModelProfileData,
    UpstreamHealthState,
    UpstreamTimeoutError,
)


def _parse_sse_frames(raw_text: str) -> list[tuple[str, dict[str, object]]]:
    frames: list[tuple[str, dict[str, object]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line.removeprefix("event: ").strip()
            elif line.startswith("data: "):
                data_line = line.removeprefix("data: ").strip()
        frames.append((event_name, json.loads(data_line)))
    return frames


@pytest.mark.integration
async def test_stream_endpoint_emits_incremental_tokens_and_done_with_usage(
    async_client: httpx.AsyncClient,
    test_settings: Settings,
    mock_vllm_router: respx.MockRouter,
) -> None:
    sse_chunks = [
        {"model": test_settings.model_name, "choices": [{"delta": {"content": "Paged"}}]},
        {
            "model": test_settings.model_name,
            "choices": [{"delta": {"content": "Attention"}, "finish_reason": "stop"}],
        },
        {
            "model": test_settings.model_name,
            "choices": [],
            "usage": {"prompt_tokens": 15, "completion_tokens": 2, "total_tokens": 17},
        },
    ]
    sse_payload = (
        "".join(f"data: {json.dumps(item)}\n\n" for item in sse_chunks) + "data: [DONE]\n\n"
    )
    mock_vllm_router.post("/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_payload.encode("utf-8"),
        )
    )

    resp = await async_client.post(
        "/v1/generate/stream",
        headers={"X-Request-ID": "stream-req-1"},
        json={"prompt": "Explain PagedAttention", "max_tokens": 64},
    )

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["cache-control"] == "no-cache"
    assert resp.headers["x-accel-buffering"] == "no"
    assert resp.headers["x-request-id"] == "stream-req-1"

    frames = _parse_sse_frames(resp.text)
    assert [name for name, _ in frames] == ["token", "token", "done"]
    assert frames[0][1] == {"request_id": "stream-req-1", "index": 0, "delta": "Paged"}
    assert frames[1][1] == {"request_id": "stream-req-1", "index": 1, "delta": "Attention"}

    done_data = frames[2][1]
    assert done_data["request_id"] == "stream-req-1"
    assert done_data["model"] == test_settings.model_name
    assert done_data["finish_reason"] == "stop"
    assert done_data["usage"] == {"prompt_tokens": 15, "completion_tokens": 2, "total_tokens": 17}
    assert isinstance(done_data["latency_ms"], float)


@pytest.mark.integration
async def test_stream_endpoint_returns_pre_stream_json_errors_for_validation_and_upstream(
    async_client: httpx.AsyncClient,
    mock_vllm_router: respx.MockRouter,
) -> None:
    route = mock_vllm_router.post("/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(503, text="loading secret_path"),
            httpx.ConnectError("connection refused"),
            httpx.ReadTimeout("timeout opening stream"),
        ]
    )

    r_422 = await async_client.post("/v1/generate/stream", json={"prompt": "   "})
    assert r_422.status_code == 422
    assert r_422.headers["content-type"].startswith("application/json")
    assert r_422.json()["error_code"] == "VALIDATION_ERROR"
    assert not route.called

    r_503 = await async_client.post("/v1/generate/stream", json={"prompt": "Hello"})
    assert r_503.status_code == 503
    assert r_503.json()["error_code"] == "MODEL_NOT_READY"
    assert "secret_path" not in r_503.text

    r_502 = await async_client.post("/v1/generate/stream", json={"prompt": "Hello"})
    assert r_502.status_code == 502
    assert r_502.json()["error_code"] == "UPSTREAM_UNAVAILABLE"

    r_504 = await async_client.post("/v1/generate/stream", json={"prompt": "Hello"})
    assert r_504.status_code == 504
    assert r_504.json()["error_code"] == "UPSTREAM_TIMEOUT"


@pytest.mark.integration
async def test_stream_endpoint_emits_sanitized_mid_stream_error_event(
    test_settings: Settings,
) -> None:
    class _MidStreamFailStream:
        def __init__(self) -> None:
            self.closed = False

        def __aiter__(self) -> AsyncIterator[InferenceStreamChunk]:
            return self._iterate()

        async def _iterate(self) -> AsyncIterator[InferenceStreamChunk]:
            yield InferenceStreamChunk(delta="partial", model=test_settings.model_name)
            raise UpstreamTimeoutError("Inference backend timed out during streaming generation.")

        async def aclose(self) -> None:
            self.closed = True

    spy_stream = _MidStreamFailStream()

    class _MidStreamFailClient:
        async def check_readiness(self) -> UpstreamHealthState:
            raise NotImplementedError

        async def get_model_profile(self) -> ModelProfileData:
            raise NotImplementedError

        async def generate(
            self,
            params: InferenceGenerationParams,
            request_id: str,
        ) -> InferenceGenerationResult:
            raise NotImplementedError

        async def open_stream(
            self,
            params: InferenceGenerationParams,
            request_id: str,
        ) -> InferenceStream:
            return spy_stream

        async def aclose(self) -> None:
            return None

    app = create_app(settings=test_settings, inference_client=_MidStreamFailClient())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
            resp = await client.post(
                "/v1/generate/stream",
                headers={"X-Request-ID": "mid-err-1"},
                json={"prompt": "Trigger mid-stream timeout"},
            )

    assert resp.status_code == 200
    frames = _parse_sse_frames(resp.text)
    assert [name for name, _ in frames] == ["token", "error"]
    assert frames[0][1]["delta"] == "partial"
    assert frames[1][1]["error_code"] == "UPSTREAM_TIMEOUT"
    assert frames[1][1]["request_id"] == "mid-err-1"
    assert "Traceback" not in resp.text
    assert spy_stream.closed is True


@pytest.mark.integration
async def test_stream_endpoint_closes_upstream_stream_on_early_client_disconnect(
    test_settings: Settings,
) -> None:
    class _LongSpyStream:
        def __init__(self) -> None:
            self.closed = False
            self.yielded = 0

        def __aiter__(self) -> AsyncIterator[InferenceStreamChunk]:
            return self._iterate()

        async def _iterate(self) -> AsyncIterator[InferenceStreamChunk]:
            for idx in range(50):
                self.yielded += 1
                yield InferenceStreamChunk(
                    delta=f"tok-{idx} ",
                    model=test_settings.model_name,
                    finish_reason="stop" if idx == 49 else None,
                    usage=(
                        InferenceTokenUsage(prompt_tokens=4, completion_tokens=50, total_tokens=54)
                        if idx == 49
                        else None
                    ),
                )

        async def aclose(self) -> None:
            self.closed = True

    spy_stream = _LongSpyStream()

    class _LongStreamClient:
        async def check_readiness(self) -> UpstreamHealthState:
            raise NotImplementedError

        async def get_model_profile(self) -> ModelProfileData:
            raise NotImplementedError

        async def generate(
            self,
            params: InferenceGenerationParams,
            request_id: str,
        ) -> InferenceGenerationResult:
            raise NotImplementedError

        async def open_stream(
            self,
            params: InferenceGenerationParams,
            request_id: str,
        ) -> InferenceStream:
            return spy_stream

        async def aclose(self) -> None:
            return None

    app = create_app(settings=test_settings, inference_client=_LongStreamClient())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client,
            client.stream(
                "POST",
                "/v1/generate/stream",
                json={"prompt": "Write a long response", "max_tokens": 256},
            ) as resp,
        ):
            assert resp.status_code == 200
            received_lines: list[str] = []
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    received_lines.append(line)
                    if len(received_lines) == 1:
                        break

    assert len(received_lines) == 1
    assert spy_stream.closed is True
