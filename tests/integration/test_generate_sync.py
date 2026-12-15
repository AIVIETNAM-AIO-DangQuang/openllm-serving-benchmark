"""Integration tests for POST /v1/generate (sync success, validation, and upstream failures)."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from src.config.settings import Settings
from src.gateway.app import create_app


@pytest.mark.integration
async def test_generate_sync_happy_path_and_default_max_tokens(
    async_client: httpx.AsyncClient,
    test_settings: Settings,
    mock_vllm_router: respx.MockRouter,
) -> None:
    route = mock_vllm_router.post("/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": test_settings.model_name,
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "TTFT is time to first token."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            },
        )
    )

    resp = await async_client.post(
        "/v1/generate",
        headers={"X-Request-ID": "sync-req-1"},
        json={"prompt": "What is TTFT?", "temperature": 0.1},
    )

    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "sync-req-1"
    body = resp.json()
    assert body["request_id"] == "sync-req-1"
    assert body["model"] == test_settings.model_name
    assert body["generated_text"] == "TTFT is time to first token."
    assert body["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
    assert body["latency_ms"] >= 0.0

    sent = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert sent["max_tokens"] == test_settings.default_max_tokens


@pytest.mark.integration
async def test_generate_sync_null_usage_is_preserved(
    async_client: httpx.AsyncClient,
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
                        "message": {"role": "assistant", "content": "No usage returned."},
                        "finish_reason": "length",
                    }
                ],
            },
        )
    )

    resp = await async_client.post("/v1/generate", json={"prompt": "Hello", "max_tokens": 16})

    assert resp.status_code == 200
    assert resp.json()["usage"] == {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
    }


@pytest.mark.integration
async def test_generate_sync_rejects_malformed_json_with_400(
    async_client: httpx.AsyncClient,
    mock_vllm_router: respx.MockRouter,
) -> None:
    route = mock_vllm_router.post("/v1/chat/completions").mock(return_value=httpx.Response(200))

    resp = await async_client.post(
        "/v1/generate",
        content="{invalid-json",
        headers={"Content-Type": "application/json"},
    )

    assert resp.status_code == 400
    body = resp.json()
    assert body["error_code"] == "VALIDATION_ERROR"
    assert body["request_id"] == resp.headers["X-Request-ID"]
    assert not route.called


@pytest.mark.integration
@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": "   "},
        {"prompt": "x" * 5000},
        {"prompt": "ok", "max_tokens": 999},
        {"prompt": "ok", "temperature": -1.0},
        {"prompt": "ok", "top_p": 0.0},
        {"prompt": "ok", "unknown_param": 123},
    ],
)
async def test_generate_sync_rejects_invalid_inputs_with_422_without_calling_upstream(
    async_client: httpx.AsyncClient,
    mock_vllm_router: respx.MockRouter,
    payload: dict[str, object],
) -> None:
    route = mock_vllm_router.post("/v1/chat/completions").mock(return_value=httpx.Response(200))

    resp = await async_client.post("/v1/generate", json=payload)

    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] == "VALIDATION_ERROR"
    assert body["details"] is not None
    assert len(body["details"]) >= 1
    assert not route.called


@pytest.mark.integration
async def test_generate_sync_maps_upstream_failures_and_sanitizes_errors(
    async_client: httpx.AsyncClient,
    mock_vllm_router: respx.MockRouter,
) -> None:
    mock_vllm_router.post("/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(503, text="Traceback: /internal/vllm/engine.py secret_key=abc"),
            httpx.ConnectError("Connection refused to http://vllm.test:8000"),
            httpx.ReadTimeout("Read timeout after 10s"),
            httpx.Response(500, text="CUDA OOM /root/.cache/hf_secret_123"),
        ]
    )

    r_503 = await async_client.post("/v1/generate", json={"prompt": "test"})
    assert r_503.status_code == 503
    assert r_503.json()["error_code"] == "MODEL_NOT_READY"
    assert "Traceback" not in r_503.text
    assert "secret_key" not in r_503.text

    r_502_down = await async_client.post("/v1/generate", json={"prompt": "test"})
    assert r_502_down.status_code == 502
    assert r_502_down.json()["error_code"] == "UPSTREAM_UNAVAILABLE"
    assert "vllm.test" not in r_502_down.text

    r_504 = await async_client.post("/v1/generate", json={"prompt": "test"})
    assert r_504.status_code == 504
    assert r_504.json()["error_code"] == "UPSTREAM_TIMEOUT"

    r_502_err = await async_client.post("/v1/generate", json={"prompt": "test"})
    assert r_502_err.status_code == 502
    assert r_502_err.json()["error_code"] == "UPSTREAM_ERROR"
    assert "hf_secret_123" not in r_502_err.text


@pytest.mark.integration
async def test_unhandled_exception_returns_sanitized_500(test_settings: Settings) -> None:
    class BrokenInferenceClient:
        async def check_readiness(self) -> object:
            raise RuntimeError("sensitive internal stack details")

        async def get_model_profile(self) -> object:
            raise RuntimeError("sensitive internal stack details")

        async def generate(self, params: object, request_id: str) -> object:
            raise RuntimeError("sensitive_db_password_leak")

        async def aclose(self) -> None:
            return None

    app = create_app(
        settings=test_settings,
        inference_client=BrokenInferenceClient(),  # type: ignore[arg-type]
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
            resp = await client.post("/v1/generate", json={"prompt": "trigger 500"})

    assert resp.status_code == 500
    body = resp.json()
    assert body["error_code"] == "INTERNAL_ERROR"
    assert "sensitive_db_password_leak" not in resp.text
    assert "Traceback" not in resp.text
