"""Benchmark HTTP & SSE request client capturing exact monotonic timings and failure types."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from src.benchmark.config import RawRequestRecord, RequestPhase


def _classify_http_status(status_code: int) -> tuple[str, bool]:
    if status_code == 504:
        return "timeout", True
    if status_code in {502, 503}:
        return "upstream_unavailable", False
    if status_code in {400, 422}:
        return "validation_error", False
    return f"http_{status_code}", False


def _parse_int_or_none(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _extract_usage(usage_obj: object) -> tuple[int | None, int | None]:
    if not isinstance(usage_obj, dict):
        return None, None
    return (
        _parse_int_or_none(usage_obj.get("prompt_tokens")),
        _parse_int_or_none(usage_obj.get("completion_tokens")),
    )


def _compute_itl_ms(
    *,
    first_token_s: float | None,
    end_s: float,
    completion_tokens: int | None,
) -> float | None:
    if first_token_s is None or completion_tokens is None or completion_tokens <= 1:
        return None
    decode_ms = max(0.0, (end_s - first_token_s) * 1000.0)
    return decode_ms / (completion_tokens - 1)


def execute_benchmark_request(
    *,
    client: httpx.Client,
    request_index: int,
    phase: RequestPhase,
    prompt: str,
    generation_params: dict[str, Any],
    stream: bool,
    timeout_seconds: float,
) -> RawRequestRecord:
    """Execute one sync or SSE streaming request and return a complete RawRequestRecord."""
    payload: dict[str, Any] = {"prompt": prompt, **generation_params}
    timeout = httpx.Timeout(
        connect=min(5.0, timeout_seconds),
        read=timeout_seconds,
        write=min(5.0, timeout_seconds),
        pool=min(5.0, timeout_seconds),
    )

    dispatch_s = time.perf_counter()
    if stream:
        return _execute_streaming_request(
            client=client,
            request_index=request_index,
            phase=phase,
            prompt_chars=len(prompt),
            payload=payload,
            timeout=timeout,
            dispatch_s=dispatch_s,
            overall_timeout_s=timeout_seconds,
        )
    return _execute_sync_request(
        client=client,
        request_index=request_index,
        phase=phase,
        prompt_chars=len(prompt),
        payload=payload,
        timeout=timeout,
        dispatch_s=dispatch_s,
    )


def _execute_sync_request(
    *,
    client: httpx.Client,
    request_index: int,
    phase: RequestPhase,
    prompt_chars: int,
    payload: dict[str, Any],
    timeout: httpx.Timeout,
    dispatch_s: float,
) -> RawRequestRecord:
    try:
        resp = client.post("/v1/generate", json=payload, timeout=timeout)
    except httpx.TimeoutException:
        end_s = time.perf_counter()
        return RawRequestRecord(
            request_index=request_index,
            phase=phase,
            prompt_chars=prompt_chars,
            dispatch_monotonic_s=dispatch_s,
            end_monotonic_s=end_s,
            success=False,
            timed_out=True,
            error_type="timeout",
            error_message="Client request timed out.",
        )
    except httpx.HTTPError as exc:
        end_s = time.perf_counter()
        return RawRequestRecord(
            request_index=request_index,
            phase=phase,
            prompt_chars=prompt_chars,
            dispatch_monotonic_s=dispatch_s,
            end_monotonic_s=end_s,
            success=False,
            timed_out=False,
            error_type="connection_error",
            error_message=type(exc).__name__,
        )

    end_s = time.perf_counter()
    request_id = resp.headers.get("X-Request-ID")

    if resp.status_code != 200:
        err_type, is_timeout = _classify_http_status(resp.status_code)
        return RawRequestRecord(
            request_index=request_index,
            phase=phase,
            request_id=request_id,
            prompt_chars=prompt_chars,
            dispatch_monotonic_s=dispatch_s,
            end_monotonic_s=end_s,
            success=False,
            timed_out=is_timeout,
            http_status=resp.status_code,
            error_type=err_type,
            error_message=f"HTTP {resp.status_code}",
        )

    try:
        body: Any = resp.json()
    except ValueError:
        return RawRequestRecord(
            request_index=request_index,
            phase=phase,
            request_id=request_id,
            prompt_chars=prompt_chars,
            dispatch_monotonic_s=dispatch_s,
            end_monotonic_s=end_s,
            success=False,
            timed_out=False,
            http_status=200,
            error_type="invalid_response",
            error_message="Malformed JSON response.",
        )

    if not isinstance(body, dict) or not isinstance(body.get("generated_text"), str):
        return RawRequestRecord(
            request_index=request_index,
            phase=phase,
            request_id=request_id,
            prompt_chars=prompt_chars,
            dispatch_monotonic_s=dispatch_s,
            end_monotonic_s=end_s,
            success=False,
            timed_out=False,
            http_status=200,
            error_type="invalid_response",
            error_message="Missing generated_text field.",
        )

    prompt_tokens, completion_tokens = _extract_usage(body.get("usage"))
    e2e_ms = max(0.0, (end_s - dispatch_s) * 1000.0)
    return RawRequestRecord(
        request_index=request_index,
        phase=phase,
        request_id=str(body.get("request_id") or request_id or "") or None,
        prompt_chars=prompt_chars,
        dispatch_monotonic_s=dispatch_s,
        first_token_monotonic_s=None,
        end_monotonic_s=end_s,
        success=True,
        timed_out=False,
        http_status=200,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_ms=None,
        e2e_latency_ms=e2e_ms,
        itl_ms=None,
    )


def _execute_streaming_request(
    *,
    client: httpx.Client,
    request_index: int,
    phase: RequestPhase,
    prompt_chars: int,
    payload: dict[str, Any],
    timeout: httpx.Timeout,
    dispatch_s: float,
    overall_timeout_s: float,
) -> RawRequestRecord:
    first_token_s: float | None = None
    request_id: str | None = None
    http_status: int | None = None

    try:
        with client.stream(
            "POST",
            "/v1/generate/stream",
            json=payload,
            headers={"Accept": "text/event-stream"},
            timeout=timeout,
        ) as resp:
            http_status = resp.status_code
            request_id = resp.headers.get("X-Request-ID")

            if resp.status_code != 200:
                resp.read()
                end_s = time.perf_counter()
                err_type, is_timeout = _classify_http_status(resp.status_code)
                return RawRequestRecord(
                    request_index=request_index,
                    phase=phase,
                    request_id=request_id,
                    prompt_chars=prompt_chars,
                    dispatch_monotonic_s=dispatch_s,
                    end_monotonic_s=end_s,
                    success=False,
                    timed_out=is_timeout,
                    http_status=resp.status_code,
                    error_type=err_type,
                    error_message=f"HTTP {resp.status_code}",
                )

            current_event = ""
            data_lines: list[str] = []
            saw_done = False
            prompt_tokens: int | None = None
            completion_tokens: int | None = None

            for raw_line in resp.iter_lines():
                now_s = time.perf_counter()
                if (now_s - dispatch_s) > overall_timeout_s:
                    return RawRequestRecord(
                        request_index=request_index,
                        phase=phase,
                        request_id=request_id,
                        prompt_chars=prompt_chars,
                        dispatch_monotonic_s=dispatch_s,
                        first_token_monotonic_s=first_token_s,
                        end_monotonic_s=now_s,
                        success=False,
                        timed_out=True,
                        http_status=200,
                        error_type="timeout",
                        error_message="Streaming request exceeded overall timeout.",
                    )

                line = raw_line.rstrip("\r")
                if line == "":
                    if not current_event and not data_lines:
                        continue
                    raw_data = "\n".join(data_lines)
                    evt = current_event
                    current_event = ""
                    data_lines = []

                    try:
                        evt_payload: Any = json.loads(raw_data)
                    except ValueError:
                        end_s = time.perf_counter()
                        return RawRequestRecord(
                            request_index=request_index,
                            phase=phase,
                            request_id=request_id,
                            prompt_chars=prompt_chars,
                            dispatch_monotonic_s=dispatch_s,
                            first_token_monotonic_s=first_token_s,
                            end_monotonic_s=end_s,
                            success=False,
                            timed_out=False,
                            http_status=200,
                            error_type="invalid_response",
                            error_message="Malformed JSON in SSE event.",
                        )

                    if evt == "token":
                        delta = evt_payload.get("delta") if isinstance(evt_payload, dict) else None
                        if first_token_s is None and isinstance(delta, str) and len(delta) > 0:
                            first_token_s = now_s
                    elif evt == "done":
                        saw_done = True
                        if isinstance(evt_payload, dict):
                            if isinstance(evt_payload.get("request_id"), str):
                                request_id = evt_payload["request_id"]
                            prompt_tokens, completion_tokens = _extract_usage(
                                evt_payload.get("usage")
                            )
                        break
                    elif evt == "error":
                        end_s = time.perf_counter()
                        err_code = (
                            str(evt_payload.get("error_code", "STREAM_ERROR"))
                            if isinstance(evt_payload, dict)
                            else "STREAM_ERROR"
                        )
                        is_timeout = err_code == "UPSTREAM_TIMEOUT"
                        err_msg = (
                            str(evt_payload.get("message", "Mid-stream error"))
                            if isinstance(evt_payload, dict)
                            else "Mid-stream error"
                        )
                        return RawRequestRecord(
                            request_index=request_index,
                            phase=phase,
                            request_id=request_id,
                            prompt_chars=prompt_chars,
                            dispatch_monotonic_s=dispatch_s,
                            first_token_monotonic_s=first_token_s,
                            end_monotonic_s=end_s,
                            success=False,
                            timed_out=is_timeout,
                            http_status=200,
                            error_type="timeout" if is_timeout else "stream_error",
                            error_message=err_msg,
                        )
                elif line.startswith(":"):
                    continue
                elif line.startswith("event:"):
                    current_event = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())

            end_s = time.perf_counter()
            if not saw_done:
                return RawRequestRecord(
                    request_index=request_index,
                    phase=phase,
                    request_id=request_id,
                    prompt_chars=prompt_chars,
                    dispatch_monotonic_s=dispatch_s,
                    first_token_monotonic_s=first_token_s,
                    end_monotonic_s=end_s,
                    success=False,
                    timed_out=False,
                    http_status=200,
                    error_type="stream_error",
                    error_message="SSE stream ended without event: done.",
                )

            e2e_ms = max(0.0, (end_s - dispatch_s) * 1000.0)
            has_tokens = completion_tokens is None or completion_tokens >= 1
            ttft_ms = (
                max(0.0, (first_token_s - dispatch_s) * 1000.0)
                if first_token_s is not None and has_tokens
                else None
            )
            itl_ms = _compute_itl_ms(
                first_token_s=first_token_s,
                end_s=end_s,
                completion_tokens=completion_tokens,
            )
            return RawRequestRecord(
                request_index=request_index,
                phase=phase,
                request_id=request_id,
                prompt_chars=prompt_chars,
                dispatch_monotonic_s=dispatch_s,
                first_token_monotonic_s=first_token_s if has_tokens else None,
                end_monotonic_s=end_s,
                success=True,
                timed_out=False,
                http_status=200,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                ttft_ms=ttft_ms,
                e2e_latency_ms=e2e_ms,
                itl_ms=itl_ms,
            )
    except httpx.TimeoutException:
        end_s = time.perf_counter()
        return RawRequestRecord(
            request_index=request_index,
            phase=phase,
            request_id=request_id,
            prompt_chars=prompt_chars,
            dispatch_monotonic_s=dispatch_s,
            first_token_monotonic_s=first_token_s,
            end_monotonic_s=end_s,
            success=False,
            timed_out=True,
            http_status=http_status,
            error_type="timeout",
            error_message="Streaming request timed out.",
        )
    except httpx.HTTPError as exc:
        end_s = time.perf_counter()
        return RawRequestRecord(
            request_index=request_index,
            phase=phase,
            request_id=request_id,
            prompt_chars=prompt_chars,
            dispatch_monotonic_s=dispatch_s,
            first_token_monotonic_s=first_token_s,
            end_monotonic_s=end_s,
            success=False,
            timed_out=False,
            http_status=http_status,
            error_type="connection_error",
            error_message=type(exc).__name__,
        )
