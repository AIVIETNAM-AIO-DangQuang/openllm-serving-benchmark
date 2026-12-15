"""Integration tests for GET /metrics Prometheus instrumentation and safety."""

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
    ModelProfileData,
    UpstreamHealthState,
)


@pytest.mark.integration
async def test_metrics_tracks_sync_stream_ttft_tokens_errors_and_readiness(
    async_client: httpx.AsyncClient,
    test_settings: Settings,
    mock_vllm_router: respx.MockRouter,
) -> None:
    mock_vllm_router.get("/health").mock(side_effect=[httpx.Response(503), httpx.Response(200)])
    mock_vllm_router.get("/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": test_settings.model_name}]})
    )

    sse_chunks = [
        {"model": test_settings.model_name, "choices": [{"delta": {"content": "Hi"}}]},
        {
            "model": test_settings.model_name,
            "choices": [],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        },
    ]
    sse_payload = (
        "".join(f"data: {json.dumps(item)}\n\n" for item in sse_chunks) + "data: [DONE]\n\n"
    )

    mock_vllm_router.post("/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "model": test_settings.model_name,
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                },
            ),
            httpx.ReadTimeout("timeout"),
            httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse_payload.encode("utf-8"),
            ),
        ]
    )

    # Toggle readiness 0 -> 1
    r_not_ready = await async_client.get("/ready")
    assert r_not_ready.status_code == 503
    m_not_ready = await async_client.get("/metrics")
    assert "gateway_model_ready 0.0" in m_not_ready.text

    r_ready = await async_client.get("/ready")
    assert r_ready.status_code == 200

    # Sync success + timeout + streaming success
    secret_prompt = "PRIVATE_USER_PROMPT_DO_NOT_LEAK_IN_METRICS"
    assert (
        await async_client.post("/v1/generate", json={"prompt": secret_prompt})
    ).status_code == 200
    assert (
        await async_client.post("/v1/generate", json={"prompt": "trigger timeout"})
    ).status_code == 504
    assert (
        await async_client.post("/v1/generate/stream", json={"prompt": "stream me"})
    ).status_code == 200

    metrics_resp = await async_client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "text/plain" in metrics_resp.headers["content-type"]

    body = metrics_resp.text
    assert secret_prompt not in body
    assert "gateway_model_ready 1.0" in body
    sync_ok_line = (
        'gateway_requests_total{endpoint="/v1/generate",method="POST",'
        'outcome="success",status_code="200",stream="false"} 1.0'
    )
    sync_timeout_line = (
        'gateway_requests_total{endpoint="/v1/generate",method="POST",'
        'outcome="timeout",status_code="504",stream="false"} 1.0'
    )
    stream_ok_line = (
        'gateway_requests_total{endpoint="/v1/generate/stream",method="POST",'
        'outcome="success",status_code="200",stream="true"} 1.0'
    )
    assert sync_ok_line in body
    assert sync_timeout_line in body
    assert stream_ok_line in body
    assert 'gateway_upstream_errors_total{error_type="timeout"} 1.0' in body
    assert 'gateway_tokens_total{direction="prompt"} 12.0' in body
    assert 'gateway_tokens_total{direction="completion"} 5.0' in body
    assert "gateway_ttft_seconds_count 1.0" in body
    assert 'gateway_requests_in_flight{endpoint="/v1/generate",stream="false"} 0.0' in body
    assert 'gateway_requests_in_flight{endpoint="/v1/generate/stream",stream="true"} 0.0' in body


@pytest.mark.integration
async def test_metrics_in_flight_returns_to_zero_after_early_stream_disconnect(
    test_settings: Settings,
) -> None:
    class _SpyStream:
        def __init__(self) -> None:
            self.closed = False

        def __aiter__(self) -> AsyncIterator[InferenceStreamChunk]:
            return self._iterate()

        async def _iterate(self) -> AsyncIterator[InferenceStreamChunk]:
            for idx in range(20):
                yield InferenceStreamChunk(delta=f"w{idx}", model=test_settings.model_name)

        async def aclose(self) -> None:
            self.closed = True

    spy = _SpyStream()

    class _SpyClient:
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
            return spy

        async def aclose(self) -> None:
            return None

    app = create_app(settings=test_settings, inference_client=_SpyClient())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
            async with client.stream(
                "POST",
                "/v1/generate/stream",
                json={"prompt": "Abort early"},
            ) as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        break

            metrics_resp = await client.get("/metrics")

    assert spy.closed is True
    assert (
        'gateway_requests_in_flight{endpoint="/v1/generate/stream",stream="true"} 0.0'
        in metrics_resp.text
    )
