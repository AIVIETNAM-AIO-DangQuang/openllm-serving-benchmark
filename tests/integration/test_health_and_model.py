"""Integration tests for /health, /ready separation, /model profile, and X-Request-ID."""

from __future__ import annotations

import httpx
import pytest
import respx

from src.config.settings import Settings
from src.gateway.app import create_app


@pytest.mark.integration
async def test_health_returns_200_even_when_vllm_is_down(
    async_client: httpx.AsyncClient,
    mock_vllm_router: respx.MockRouter,
) -> None:
    health_route = mock_vllm_router.get("/health").mock(
        side_effect=httpx.ConnectError("Connection refused")
    )

    resp = await async_client.get("/health", headers={"X-Request-ID": "client-req-01"})

    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "client-req-01"
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "openllm-api-gateway"
    assert "timestamp" in body
    assert not health_route.called


@pytest.mark.integration
async def test_ready_returns_503_across_loading_down_timeout_and_200_when_healthy(
    async_client: httpx.AsyncClient,
    test_settings: Settings,
    mock_vllm_router: respx.MockRouter,
) -> None:
    mock_vllm_router.get("/health").mock(
        side_effect=[
            httpx.Response(503),
            httpx.ConnectError("refused"),
            httpx.ReadTimeout("timeout"),
            httpx.Response(200),
            httpx.Response(200),
        ]
    )
    mock_vllm_router.get("/v1/models").mock(
        side_effect=[
            httpx.Response(200, json={"data": [{"id": "wrong/model"}]}),
            httpx.Response(200, json={"data": [{"id": test_settings.model_name}]}),
        ]
    )

    r_loading = await async_client.get("/ready")
    assert r_loading.status_code == 503
    assert r_loading.json()["status"] == "not_ready"
    assert r_loading.json()["upstream_status"] == "loading"

    r_down = await async_client.get("/ready")
    assert r_down.status_code == 503
    assert r_down.json()["upstream_status"] == "unavailable"

    r_timeout = await async_client.get("/ready")
    assert r_timeout.status_code == 503
    assert r_timeout.json()["upstream_status"] == "timeout"

    r_missing = await async_client.get("/ready")
    assert r_missing.status_code == 503
    assert r_missing.json()["upstream_status"] == "loading"

    r_ready = await async_client.get("/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["status"] == "ready"
    assert r_ready.json()["upstream_status"] == "healthy"
    assert r_ready.json()["reason"] is None


@pytest.mark.integration
async def test_model_endpoint_tracks_cold_start_and_omits_hf_token(
    mock_vllm_router: respx.MockRouter,
) -> None:
    secret_token = "hf_do_not_expose_secret_token"
    settings = Settings(
        _env_file=None,
        vllm_base_url="http://vllm.test:8000",
        hf_token=secret_token,
        gpu_device_name="NVIDIA GeForce RTX 3060 Laptop GPU",
    )
    mock_vllm_router.get("/health").mock(side_effect=[httpx.Response(503), httpx.Response(200)])
    mock_vllm_router.get("/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": settings.model_name}]})
    )

    app = create_app(settings=settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
            resp_loading = await client.get("/model")
            resp_ready = await client.get("/model")

    assert resp_loading.status_code == 200
    assert resp_loading.json()["status"] == "loading"
    assert resp_loading.json()["model_load_time_seconds"] is None

    assert resp_ready.status_code == 200
    body = resp_ready.json()
    assert body["status"] == "ready"
    assert body["model_id"] == settings.model_name
    assert body["gpu_device"] == "NVIDIA GeForce RTX 3060 Laptop GPU"
    assert body["model_load_time_seconds"] is not None
    assert body["serving_config"]["dtype"] == "bfloat16"
    assert secret_token not in resp_ready.text


@pytest.mark.integration
async def test_invalid_request_id_header_is_replaced_with_uuid(
    async_client: httpx.AsyncClient,
) -> None:
    resp = await async_client.get("/health", headers={"X-Request-ID": "bad\nheader value!!"})
    assert resp.status_code == 200
    returned_id = resp.headers["X-Request-ID"]
    assert "bad" not in returned_id
    assert len(returned_id) == 36
