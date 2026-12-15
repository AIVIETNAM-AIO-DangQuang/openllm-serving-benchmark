"""vLLM HTTP adapter implementing InferenceClient over vLLM's OpenAI-compatible server."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from typing import Any

import httpx

from src.config.settings import Settings
from src.inference.base import (
    FinishReason,
    InferenceGenerationParams,
    InferenceGenerationResult,
    InferenceStream,
    InferenceStreamChunk,
    InferenceTokenUsage,
    ModelNotReadyError,
    ModelProfileData,
    ModelStatus,
    UpstreamHealthState,
    UpstreamProtocolError,
    UpstreamTimeoutError,
    UpstreamUnavailableError,
)
from src.monitoring.logging import get_logger

_VALID_FINISH_REASONS: frozenset[str] = frozenset({"stop", "length"})


def _normalize_finish_reason(raw_reason: object) -> FinishReason:
    if isinstance(raw_reason, str) and raw_reason in _VALID_FINISH_REASONS:
        return "stop" if raw_reason == "stop" else "length"
    return "unknown"


def _parse_non_negative_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _parse_usage(raw_usage: object) -> InferenceTokenUsage:
    if not isinstance(raw_usage, dict):
        return InferenceTokenUsage(
            prompt_tokens=None,
            completion_tokens=None,
            total_tokens=None,
        )
    prompt_tokens = _parse_non_negative_int(raw_usage.get("prompt_tokens"))
    completion_tokens = _parse_non_negative_int(raw_usage.get("completion_tokens"))
    total_tokens = _parse_non_negative_int(raw_usage.get("total_tokens"))
    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = prompt_tokens + completion_tokens
    return InferenceTokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


class VLLMResponseStream:
    """Async iterator wrapping an open httpx SSE response from vLLM with guaranteed cleanup."""

    def __init__(
        self,
        *,
        stream_ctx: AbstractAsyncContextManager[httpx.Response],
        response: httpx.Response,
        request_id: str,
        default_model: str,
        overall_timeout_seconds: float,
    ) -> None:
        self._stream_ctx = stream_ctx
        self._response = response
        self._request_id = request_id
        self._default_model = default_model
        self._overall_timeout_seconds = overall_timeout_seconds
        self._started_s = time.perf_counter()
        self._closed = False
        self._logger = get_logger("openllm.inference.vllm.stream")

    def __aiter__(self) -> AsyncIterator[InferenceStreamChunk]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[InferenceStreamChunk]:
        try:
            async for raw_line in self._response.aiter_lines():
                if (time.perf_counter() - self._started_s) > self._overall_timeout_seconds:
                    self._logger.warning(
                        "vllm_stream_overall_timeout",
                        request_id=self._request_id,
                        timeout_seconds=self._overall_timeout_seconds,
                    )
                    raise UpstreamTimeoutError(
                        "Inference backend timed out during streaming generation."
                    )

                line = raw_line.strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue

                data_str = line[5:].strip()
                if not data_str:
                    continue
                if data_str == "[DONE]":
                    return

                try:
                    payload: Any = json.loads(data_str)
                except ValueError as exc:
                    self._logger.error(
                        "vllm_stream_invalid_json_chunk",
                        request_id=self._request_id,
                    )
                    raise UpstreamProtocolError(
                        "Inference backend emitted a malformed streaming chunk."
                    ) from exc

                if not isinstance(payload, dict):
                    raise UpstreamProtocolError(
                        "Inference backend emitted an unexpected streaming payload."
                    )

                if "error" in payload and payload["error"] is not None:
                    self._logger.error(
                        "vllm_stream_upstream_error_chunk",
                        request_id=self._request_id,
                    )
                    raise UpstreamProtocolError(
                        "Inference backend reported an error during streaming generation."
                    )

                raw_model = payload.get("model")
                chunk_model = (
                    raw_model
                    if isinstance(raw_model, str) and raw_model.strip()
                    else self._default_model
                )

                delta_text = ""
                finish_reason: FinishReason | None = None
                choices = payload.get("choices")
                if isinstance(choices, list) and len(choices) > 0 and isinstance(choices[0], dict):
                    first_choice = choices[0]
                    delta_obj = first_choice.get("delta")
                    if isinstance(delta_obj, dict) and isinstance(delta_obj.get("content"), str):
                        delta_text = delta_obj["content"]
                    if first_choice.get("finish_reason") is not None:
                        finish_reason = _normalize_finish_reason(first_choice.get("finish_reason"))

                usage: InferenceTokenUsage | None = None
                if "usage" in payload and payload["usage"] is not None:
                    usage = _parse_usage(payload["usage"])

                if delta_text or finish_reason is not None or usage is not None:
                    yield InferenceStreamChunk(
                        delta=delta_text,
                        model=chunk_model,
                        finish_reason=finish_reason,
                        usage=usage,
                    )
        except httpx.TimeoutException as exc:
            self._logger.warning(
                "vllm_stream_read_timeout",
                request_id=self._request_id,
                timeout_seconds=self._overall_timeout_seconds,
            )
            raise UpstreamTimeoutError(
                "Inference backend timed out during streaming generation."
            ) from exc
        except httpx.HTTPError as exc:
            self._logger.error(
                "vllm_stream_transport_error",
                request_id=self._request_id,
                error_class=type(exc).__name__,
            )
            raise UpstreamUnavailableError(
                "Connection to inference backend was interrupted during streaming."
            ) from exc
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        """Close the upstream httpx response stream idempotently."""
        if self._closed:
            return
        self._closed = True
        await self._stream_ctx.__aexit__(None, None, None)


class VLLMHttpClient:
    """Async HTTP adapter for vLLM's native OpenAI-compatible API server."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._logger = get_logger("openllm.inference.vllm")
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.AsyncClient(
                base_url=settings.vllm_base_url,
                timeout=self._request_timeout(),
            )
        )
        self._started_monotonic = time.monotonic()
        self._first_probe_done = False
        self._observed_not_ready = False
        self._model_load_time_seconds: float | None = None

    def _request_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self._settings.upstream_connect_timeout_seconds,
            read=self._settings.upstream_request_timeout_seconds,
            write=self._settings.upstream_connect_timeout_seconds,
            pool=self._settings.upstream_connect_timeout_seconds,
        )

    def _readiness_timeout(self) -> httpx.Timeout:
        timeout_s = self._settings.readiness_timeout_seconds
        return httpx.Timeout(connect=timeout_s, read=timeout_s, write=timeout_s, pool=timeout_s)

    def _record_probe_outcome(self, *, is_ready: bool) -> None:
        if not is_ready:
            self._observed_not_ready = True
            self._first_probe_done = True
            return

        if self._observed_not_ready and self._model_load_time_seconds is None:
            elapsed = max(0.0, time.monotonic() - self._started_monotonic)
            self._model_load_time_seconds = round(elapsed, 3)
        self._first_probe_done = True

    async def check_readiness(self) -> UpstreamHealthState:
        """Probe vLLM /health and verify MODEL_NAME is registered in /v1/models."""
        model_id = self._settings.model_name
        timeout = self._readiness_timeout()

        try:
            health_resp = await self._client.get("/health", timeout=timeout)
        except httpx.TimeoutException:
            self._record_probe_outcome(is_ready=False)
            self._logger.warning("vllm_readiness_timeout", probe="health")
            return UpstreamHealthState(
                ready=False,
                model_id=model_id,
                upstream_status="timeout",
                reason="Inference server health check timed out.",
            )
        except httpx.HTTPError as exc:
            self._record_probe_outcome(is_ready=False)
            self._logger.warning(
                "vllm_readiness_unreachable",
                probe="health",
                error_class=type(exc).__name__,
            )
            return UpstreamHealthState(
                ready=False,
                model_id=model_id,
                upstream_status="unavailable",
                reason="Inference server is unreachable.",
            )

        if health_resp.status_code == 503:
            self._record_probe_outcome(is_ready=False)
            return UpstreamHealthState(
                ready=False,
                model_id=model_id,
                upstream_status="loading",
                reason="Inference server is starting or loading the model.",
            )
        if health_resp.status_code != 200:
            self._record_probe_outcome(is_ready=False)
            self._logger.warning(
                "vllm_health_unexpected_status",
                status_code=health_resp.status_code,
            )
            return UpstreamHealthState(
                ready=False,
                model_id=model_id,
                upstream_status="unavailable",
                reason="Inference server reported an unhealthy status.",
            )

        try:
            models_resp = await self._client.get("/v1/models", timeout=timeout)
        except httpx.TimeoutException:
            self._record_probe_outcome(is_ready=False)
            self._logger.warning("vllm_readiness_timeout", probe="models")
            return UpstreamHealthState(
                ready=False,
                model_id=model_id,
                upstream_status="timeout",
                reason="Inference server model listing timed out.",
            )
        except httpx.HTTPError as exc:
            self._record_probe_outcome(is_ready=False)
            self._logger.warning(
                "vllm_readiness_unreachable",
                probe="models",
                error_class=type(exc).__name__,
            )
            return UpstreamHealthState(
                ready=False,
                model_id=model_id,
                upstream_status="unavailable",
                reason="Inference server model endpoint is unreachable.",
            )

        if models_resp.status_code == 503:
            self._record_probe_outcome(is_ready=False)
            return UpstreamHealthState(
                ready=False,
                model_id=model_id,
                upstream_status="loading",
                reason="Model is still loading on the inference server.",
            )
        if models_resp.status_code != 200:
            self._record_probe_outcome(is_ready=False)
            self._logger.warning(
                "vllm_models_unexpected_status",
                status_code=models_resp.status_code,
            )
            return UpstreamHealthState(
                ready=False,
                model_id=model_id,
                upstream_status="unavailable",
                reason="Inference server failed to list served models.",
            )

        try:
            body: Any = models_resp.json()
        except ValueError:
            self._record_probe_outcome(is_ready=False)
            self._logger.warning("vllm_models_invalid_json")
            return UpstreamHealthState(
                ready=False,
                model_id=model_id,
                upstream_status="unavailable",
                reason="Inference server returned malformed model metadata.",
            )

        entries = body.get("data") if isinstance(body, dict) else None
        served_ids = (
            {
                item["id"]
                for item in entries
                if isinstance(item, dict) and isinstance(item.get("id"), str)
            }
            if isinstance(entries, list)
            else set()
        )
        if model_id not in served_ids:
            self._record_probe_outcome(is_ready=False)
            self._logger.warning(
                "vllm_configured_model_missing",
                expected_model=model_id,
                served_models=sorted(served_ids),
            )
            return UpstreamHealthState(
                ready=False,
                model_id=model_id,
                upstream_status="loading",
                reason="Configured model is not registered on the inference server yet.",
            )

        self._record_probe_outcome(is_ready=True)
        return UpstreamHealthState(
            ready=True,
            model_id=model_id,
            upstream_status="healthy",
            reason=None,
        )

    async def get_model_profile(self) -> ModelProfileData:
        """Build live ModelProfileData combining readiness state and serving snapshot."""
        health = await self.check_readiness()
        status: ModelStatus
        if health.ready:
            status = "ready"
        elif health.upstream_status == "loading":
            status = "loading"
        else:
            status = "unavailable"

        return ModelProfileData(
            model_id=self._settings.model_name,
            model_revision=self._settings.model_revision,
            status=status,
            model_load_time_seconds=self._model_load_time_seconds,
            gpu_device=self._settings.gpu_device_name,
            serving_config=self._settings.to_serving_config_snapshot(),
        )

    def _build_chat_payload(
        self,
        params: InferenceGenerationParams,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._settings.model_name,
            "messages": [{"role": "user", "content": params.prompt}],
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "stream": stream,
        }
        if params.stop:
            payload["stop"] = params.stop
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def generate(
        self,
        params: InferenceGenerationParams,
        request_id: str,
    ) -> InferenceGenerationResult:
        """Send a synchronous chat-completion request to vLLM and normalize the result."""
        payload = self._build_chat_payload(params, stream=False)
        headers = {"X-Request-ID": request_id}
        start_s = time.perf_counter()

        try:
            response = await self._client.post(
                "/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=self._request_timeout(),
            )
        except httpx.TimeoutException as exc:
            self._logger.warning(
                "vllm_generate_timeout",
                request_id=request_id,
                timeout_seconds=self._settings.upstream_request_timeout_seconds,
            )
            raise UpstreamTimeoutError() from exc
        except httpx.HTTPError as exc:
            self._logger.error(
                "vllm_generate_connection_error",
                request_id=request_id,
                error_class=type(exc).__name__,
            )
            raise UpstreamUnavailableError() from exc

        latency_ms = round((time.perf_counter() - start_s) * 1000.0, 3)

        if response.status_code == 503:
            self._logger.warning(
                "vllm_generate_not_ready",
                request_id=request_id,
                status_code=503,
            )
            raise ModelNotReadyError()

        if response.status_code != 200:
            self._logger.error(
                "vllm_generate_upstream_error",
                request_id=request_id,
                status_code=response.status_code,
            )
            raise UpstreamProtocolError()

        try:
            body: Any = response.json()
        except ValueError as exc:
            self._logger.error("vllm_generate_invalid_json", request_id=request_id)
            raise UpstreamProtocolError() from exc

        if not isinstance(body, dict):
            self._logger.error("vllm_generate_unexpected_body_type", request_id=request_id)
            raise UpstreamProtocolError()

        choices = body.get("choices")
        if not isinstance(choices, list) or len(choices) == 0 or not isinstance(choices[0], dict):
            self._logger.error("vllm_generate_missing_choices", request_id=request_id)
            raise UpstreamProtocolError()

        first_choice = choices[0]
        message = first_choice.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            self._logger.error("vllm_generate_missing_message_content", request_id=request_id)
            raise UpstreamProtocolError()

        served_model = body.get("model")
        model_name = (
            served_model
            if isinstance(served_model, str) and served_model.strip()
            else self._settings.model_name
        )
        finish_reason = _normalize_finish_reason(first_choice.get("finish_reason"))
        usage = _parse_usage(body.get("usage"))

        self._logger.info(
            "vllm_generate_completed",
            request_id=request_id,
            model=model_name,
            finish_reason=finish_reason,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            latency_ms=latency_ms,
        )

        return InferenceGenerationResult(
            model=model_name,
            generated_text=message["content"],
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency_ms,
        )

    async def open_stream(
        self,
        params: InferenceGenerationParams,
        request_id: str,
    ) -> InferenceStream:
        """Open a streaming chat-completion call to vLLM before flushing SSE headers."""
        payload = self._build_chat_payload(params, stream=True)
        headers = {"X-Request-ID": request_id, "Accept": "text/event-stream"}
        stream_ctx = self._client.stream(
            "POST",
            "/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=self._request_timeout(),
        )

        try:
            response = await stream_ctx.__aenter__()
        except httpx.TimeoutException as exc:
            self._logger.warning(
                "vllm_stream_open_timeout",
                request_id=request_id,
                timeout_seconds=self._settings.upstream_request_timeout_seconds,
            )
            raise UpstreamTimeoutError() from exc
        except httpx.HTTPError as exc:
            self._logger.error(
                "vllm_stream_open_connection_error",
                request_id=request_id,
                error_class=type(exc).__name__,
            )
            raise UpstreamUnavailableError() from exc

        if response.status_code != 200:
            status_code = response.status_code
            await stream_ctx.__aexit__(None, None, None)
            if status_code == 503:
                self._logger.warning(
                    "vllm_stream_not_ready",
                    request_id=request_id,
                    status_code=503,
                )
                raise ModelNotReadyError()
            self._logger.error(
                "vllm_stream_open_upstream_error",
                request_id=request_id,
                status_code=status_code,
            )
            raise UpstreamProtocolError()

        return VLLMResponseStream(
            stream_ctx=stream_ctx,
            response=response,
            request_id=request_id,
            default_model=self._settings.model_name,
            overall_timeout_seconds=self._settings.upstream_request_timeout_seconds,
        )

    async def aclose(self) -> None:
        """Close the underlying httpx.AsyncClient if owned by this adapter."""
        if self._owns_client:
            await self._client.aclose()
