"""Live SSE streaming & early client-disconnect smoke verifier for the API Gateway."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify incremental SSE streaming, TTFT, completion event, and early "
            "client disconnect against a live OpenLLM API Gateway + vLLM stack."
        )
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080",
        help="API Gateway base URL (default: http://127.0.0.1:8080).",
    )
    parser.add_argument(
        "--prompt",
        default="Count slowly from 1 to 10 separated by commas.",
        help="Prompt for the full streaming verification call.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
        help="Max tokens for the full stream test (default: 64).",
    )
    parser.add_argument(
        "--abort-after-tokens",
        type=int,
        default=2,
        help="Number of token events to read before aborting the disconnect check (default: 2).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP request timeout in seconds (default: 60.0).",
    )
    return parser.parse_args(argv)


async def _iter_sse_events(response: httpx.Response) -> Any:
    event_name: str | None = None
    data_lines: list[str] = []

    async for raw_line in response.aiter_lines():
        line = raw_line.rstrip("\r")
        if line == "":
            if event_name is not None or data_lines:
                yield event_name or "message", "\n".join(data_lines)
                event_name = None
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())


async def _run_full_stream(
    client: httpx.AsyncClient,
    prompt: str,
    max_tokens: int,
) -> dict[str, Any]:
    start_s = time.perf_counter()
    first_token_s: float | None = None
    chunks: list[str] = []
    done_payload: dict[str, Any] | None = None
    error_payload: dict[str, Any] | None = None

    async with client.stream(
        "POST",
        "/v1/generate/stream",
        json={"prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0},
        headers={"Accept": "text/event-stream"},
    ) as resp:
        if resp.status_code != 200:
            body_text = (await resp.aread()).decode("utf-8", errors="replace")
            return {
                "ok": False,
                "http_status": resp.status_code,
                "error": body_text,
            }

        async for evt_name, raw_data in _iter_sse_events(resp):
            payload = json.loads(raw_data)
            if evt_name == "token":
                if first_token_s is None and payload.get("delta"):
                    first_token_s = time.perf_counter()
                chunks.append(str(payload.get("delta", "")))
            elif evt_name == "done":
                done_payload = payload
                break
            elif evt_name == "error":
                error_payload = payload
                break

    end_s = time.perf_counter()
    ttft_ms = round((first_token_s - start_s) * 1000.0, 3) if first_token_s is not None else None
    e2e_ms = round((end_s - start_s) * 1000.0, 3)

    return {
        "ok": done_payload is not None and error_payload is None and len(chunks) > 0,
        "chunk_count": len(chunks),
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
        "generated_text": "".join(chunks),
        "done": done_payload,
        "error": error_payload,
    }


async def _run_early_disconnect_check(
    client: httpx.AsyncClient,
    abort_after_tokens: int,
) -> dict[str, Any]:
    received_tokens = 0
    async with client.stream(
        "POST",
        "/v1/generate/stream",
        json={
            "prompt": "Write a detailed multi-paragraph explanation of GPU memory hierarchies.",
            "max_tokens": 256,
            "temperature": 0.0,
        },
        headers={"Accept": "text/event-stream"},
    ) as resp:
        if resp.status_code != 200:
            return {"ok": False, "http_status": resp.status_code}
        async for evt_name, _ in _iter_sse_events(resp):
            if evt_name == "token":
                received_tokens += 1
                if received_tokens >= abort_after_tokens:
                    break
            elif evt_name in {"done", "error"}:
                break

    # Verify gateway remains immediately healthy after abrupt client disconnect
    health_resp = await client.get("/health")
    return {
        "ok": received_tokens >= 1 and health_resp.status_code == 200,
        "tokens_before_abort": received_tokens,
        "post_abort_health_status": health_resp.status_code,
    }


async def _run(args: argparse.Namespace) -> int:
    timeout = httpx.Timeout(connect=5.0, read=args.timeout, write=5.0, pool=5.0)
    async with httpx.AsyncClient(base_url=args.base_url.rstrip("/"), timeout=timeout) as client:
        try:
            full_result = await _run_full_stream(client, args.prompt, args.max_tokens)
            disconnect_result = (
                await _run_early_disconnect_check(client, args.abort_after_tokens)
                if full_result["ok"]
                else {"ok": False, "skipped": True}
            )
        except httpx.HTTPError as exc:
            report = {
                "ok": False,
                "base_url": args.base_url,
                "error_class": type(exc).__name__,
                "message": "Failed to connect to API Gateway.",
            }
            sys.stdout.write(json.dumps(report, indent=2) + "\n")
            return 1

    overall_ok = bool(full_result["ok"] and disconnect_result["ok"])
    report = {
        "ok": overall_ok,
        "base_url": args.base_url,
        "full_stream": full_result,
        "early_disconnect": disconnect_result,
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0 if overall_ok else 1


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for live SSE streaming verification."""
    args = _parse_args(argv)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
