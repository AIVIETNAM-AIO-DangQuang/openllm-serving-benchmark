"""Unit tests for VLLMHttpClient readiness checks, model profile, and sync generation."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from src.config.settings import Settings
from src.inference.base import (
    InferenceGenerationParams,
    ModelNotReadyError,
    UpstreamProtocolError,
    UpstreamTimeoutError,
    UpstreamUnavailableError,
)
from src.inference.vllm_client import VLLMHttpClient


@pytest.mark.unit
async def test_check_readiness_ready_when_health_and_model_match(
    test_settings: Settings,
    mock_vllm_router: respx.MockRouter,
) -> None:
    mock_vllm_router.get("/health").mock(return_value=httpx.Response(200))
    mock_vllm_router.get("/v1/models").mock(
        return_value=httpx.Response(
            200,
            json={"object": "list", "data": [{"id": test_settings.model_name}]},
        )
    )

    client = VLLMHttpClient(test_settings)
    try:
        state = await client.check_readiness()
        profile = await client.get_model_profile()
    finally:
        await client.aclose()

    assert state.ready is True
    assert state.upstream_status == "healthy"
    assert state.reason is None
    assert profile.status == "ready"
    assert profile.model_id == test_settings.model_name
    assert profile.gpu_device == "NVIDIA GeForce RTX 3060 Laptop GPU"
    # Already ready on first probe -> cold-start model_load_time_seconds must stay None
    assert profile.model_load_time_seconds is None


@pytest.mark.unit
async def test_cold_start_transition_records_model_load_time_once(
    test_settings: Settings,
    mock_vllm_router: respx.MockRouter,
) -> None:
    mock_vllm_router.get("/health").mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(200),
            httpx.Response(200),
        ]
    )
    mock_vllm_router.get("/v1/models").mock(
        return_value=httpx.Response(
            200,
            json={"object": "list", "data": [{"id": test_settings.model_name}]},
        )
    )

    client = VLLMHttpClient(test_settings)
    try:
        loading_profile = await client.get_model_profile()
        ready_profile_1 = await client.get_model_profile()
        ready_profile_2 = await client.get_model_profile()
    finally:
        await client.aclose()

    assert loading_profile.status == "loading"
    assert loading_profile.model_load_time_seconds is None
    assert ready_profile_1.status == "ready"
    assert ready_profile_1.model_load_time_seconds is not None
    assert ready_profile_1.model_load_time_seconds >= 0.0
    assert ready_profile_2.model_load_time_seconds == ready_profile_1.model_load_time_seconds


@pytest.mark.unit
async def test_check_readiness_loading_when_configured_model_missing(
    test_settings: Settings,
    mock_vllm_router: respx.MockRouter,
) -> None:
    mock_vllm_router.get("/health").mock(return_value=httpx.Response(200))
    mock_vllm_router.get("/v1/models").mock(
        return_value=httpx.Response(
            200,
            json={"object": "list", "data": [{"id": "other/model"}]},
        )
    )

    client = VLLMHttpClient(test_settings)
    try:
        state = await client.check_readiness()
    finally:
        await client.aclose()

    assert state.ready is False
    assert state.upstream_status == "loading"
    assert state.reason is not None


@pytest.mark.unit
async def test_check_readiness_handles_connection_error_and_timeout(
    test_settings: Settings,
    mock_vllm_router: respx.MockRouter,
) -> None:
    mock_vllm_router.get("/health").mock(
        side_effect=[
            httpx.ConnectError("Connection refused"),
            httpx.ReadTimeout("Timed out"),
        ]
    )

    client = VLLMHttpClient(test_settings)
    try:
        down_state = await client.check_readiness()
        timeout_state = await client.check_readiness()
    finally:
        await client.aclose()

    assert down_state.ready is False
    assert down_state.upstream_status == "unavailable"
    assert timeout_state.ready is False
    assert timeout_state.upstream_status == "timeout"


@pytest.mark.unit
async def test_generate_sends_chat_completions_payload_and_normalizes_usage(
    test_settings: Settings,
    mock_vllm_router: respx.MockRouter,
) -> None:
    route = mock_vllm_router.post("/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "model": test_settings.model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "PagedAttention saves VRAM."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 14,
                    "completion_tokens": 6,
                    "total_tokens": 20,
                },
            },
        )
    )

    params = InferenceGenerationParams(
        prompt="Explain PagedAttention.",
        max_tokens=64,
        temperature=0.2,
        top_p=0.95,
        stop=["\n\n"],
    )
    client = VLLMHttpClient(test_settings)
    try:
        result = await client.generate(params, request_id="req-sync-1")
    finally:
        await client.aclose()

    assert route.called
    sent_payload = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert sent_payload == {
        "model": test_settings.model_name,
        "messages": [{"role": "user", "content": "Explain PagedAttention."}],
        "max_tokens": 64,
        "temperature": 0.2,
        "top_p": 0.95,
        "stream": False,
        "stop": ["\n\n"],
    }
    assert route.calls[0].request.headers["X-Request-ID"] == "req-sync-1"
    assert result.generated_text == "PagedAttention saves VRAM."
    assert result.finish_reason == "stop"
    assert result.usage.prompt_tokens == 14
    assert result.usage.completion_tokens == 6
    assert result.usage.total_tokens == 20
    assert result.latency_ms >= 0.0


@pytest.mark.unit
async def test_generate_preserves_none_usage_and_normalizes_unknown_finish_reason(
    test_settings: Settings,
    mock_vllm_router: respx.MockRouter,
) -> None:
    mock_vllm_router.post("/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": test_settings.model_name,
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Hello"},
                        "finish_reason": "content_filter",
                    }
                ],
            },
        )
    )

    params = InferenceGenerationParams(prompt="Hi", max_tokens=16, temperature=0.0, top_p=1.0)
    client = VLLMHttpClient(test_settings)
    try:
        result = await client.generate(params, request_id="req-null-usage")
    finally:
        await client.aclose()

    assert result.finish_reason == "unknown"
    assert result.usage.prompt_tokens is None
    assert result.usage.completion_tokens is None
    assert result.usage.total_tokens is None


@pytest.mark.unit
async def test_generate_maps_upstream_errors_cleanly(
    test_settings: Settings,
    mock_vllm_router: respx.MockRouter,
) -> None:
    mock_vllm_router.post("/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(503, text="engine loading traceback secret"),
            httpx.ConnectError("connection refused"),
            httpx.ReadTimeout("read timed out"),
            httpx.Response(500, text="internal CUDA error /secret/path"),
            httpx.Response(200, json={"choices": []}),
        ]
    )

    params = InferenceGenerationParams(prompt="Ping", max_tokens=16, temperature=0.0, top_p=1.0)
    client = VLLMHttpClient(test_settings)
    try:
        with pytest.raises(ModelNotReadyError) as exc_503:
            await client.generate(params, request_id="req-1")
        assert "traceback" not in exc_503.value.message

        with pytest.raises(UpstreamUnavailableError):
            await client.generate(params, request_id="req-2")

        with pytest.raises(UpstreamTimeoutError):
            await client.generate(params, request_id="req-3")

        with pytest.raises(UpstreamProtocolError) as exc_500:
            await client.generate(params, request_id="req-4")
        assert "/secret/path" not in exc_500.value.message

        with pytest.raises(UpstreamProtocolError):
            await client.generate(params, request_id="req-5")
    finally:
        await client.aclose()


@pytest.mark.unit
async def test_open_stream_sends_include_usage_and_parses_sse_chunks(
    test_settings: Settings,
    mock_vllm_router: respx.MockRouter,
) -> None:
    sse_chunks = [
        {"model": test_settings.model_name, "choices": [{"delta": {"role": "assistant"}}]},
        {"model": test_settings.model_name, "choices": [{"delta": {"content": "Hello"}}]},
        {
            "model": test_settings.model_name,
            "choices": [{"delta": {"content": " world"}, "finish_reason": "stop"}],
        },
        {
            "model": test_settings.model_name,
            "choices": [],
            "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
        },
    ]
    sse_body = "".join(f"data: {json.dumps(item)}\n\n" for item in sse_chunks) + "data: [DONE]\n\n"
    route = mock_vllm_router.post("/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )
    )

    params = InferenceGenerationParams(
        prompt="Say hello",
        max_tokens=32,
        temperature=0.0,
        top_p=1.0,
    )
    client = VLLMHttpClient(test_settings)
    try:
        stream = await client.open_stream(params, request_id="req-stream-1")
        chunks = [chunk async for chunk in stream]
    finally:
        await client.aclose()

    assert route.called
    sent_payload = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert sent_payload["stream"] is True
    assert sent_payload["stream_options"] == {"include_usage": True}

    deltas = [c.delta for c in chunks if c.delta]
    assert deltas == ["Hello", " world"]
    assert any(c.finish_reason == "stop" for c in chunks)
    usage_chunks = [c.usage for c in chunks if c.usage is not None]
    assert len(usage_chunks) == 1
    assert usage_chunks[0].prompt_tokens == 9
    assert usage_chunks[0].completion_tokens == 2
    assert usage_chunks[0].total_tokens == 11


@pytest.mark.unit
async def test_open_stream_raises_pre_stream_and_mid_stream_errors(
    test_settings: Settings,
    mock_vllm_router: respx.MockRouter,
) -> None:
    mock_vllm_router.post("/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(503, text="loading"),
            httpx.ConnectError("down"),
            httpx.ReadTimeout("timeout"),
            httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: {broken-json\n\n',
            ),
        ]
    )

    params = InferenceGenerationParams(prompt="Test", max_tokens=16, temperature=0.0, top_p=1.0)
    client = VLLMHttpClient(test_settings)
    try:
        with pytest.raises(ModelNotReadyError):
            await client.open_stream(params, request_id="s-1")
        with pytest.raises(UpstreamUnavailableError):
            await client.open_stream(params, request_id="s-2")
        with pytest.raises(UpstreamTimeoutError):
            await client.open_stream(params, request_id="s-3")

        stream = await client.open_stream(params, request_id="s-4")
        collected: list[str] = []
        with pytest.raises(UpstreamProtocolError):
            async for chunk in stream:
                if chunk.delta:
                    collected.append(chunk.delta)
        assert collected == ["ok"]
    finally:
        await client.aclose()
