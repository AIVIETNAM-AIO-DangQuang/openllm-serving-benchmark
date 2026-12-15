"""End-to-end Docker Compose startup, cold-start readiness, inference, and shutdown verifier."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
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
            "Verify Docker Compose config, startup, /health vs /ready cold-start transition, "
            "sync + SSE streaming inference, and graceful shutdown."
        )
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Path to env file passed to docker compose (default: .env).",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080",
        help="API Gateway URL exposed by Docker Compose (default: http://127.0.0.1:8080).",
    )
    parser.add_argument(
        "--wait-ready-seconds",
        type=float,
        default=240.0,
        help="Maximum seconds to wait for /ready to return HTTP 200 (default: 240).",
    )
    parser.add_argument(
        "--skip-up",
        action="store_true",
        help="Skip running `docker compose up -d --build` (verify an already-running stack).",
    )
    parser.add_argument(
        "--keep-running",
        action="store_true",
        help="Skip running `docker compose down` at the end of verification.",
    )
    return parser.parse_args(argv)


def _run_compose(env_file: str, compose_args: list[str]) -> subprocess.CompletedProcess[str]:
    cmd = ["docker", "compose", "--env-file", env_file, *compose_args]
    return subprocess.run(
        cmd,
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


async def _verify_http_flows(
    base_url: str,
    wait_ready_seconds: float,
) -> dict[str, Any]:
    timeout = httpx.Timeout(connect=5.0, read=60.0, write=5.0, pool=5.0)
    health_ok = False
    observed_cold_not_ready = False
    ready_ok = False
    model_profile: dict[str, Any] | None = None
    sync_ok = False
    stream_ok = False
    stream_tokens = 0

    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout) as client:
        # 1. Wait briefly for gateway /health == 200
        health_deadline = time.monotonic() + 30.0
        while time.monotonic() < health_deadline:
            try:
                resp = await client.get("/health")
                if resp.status_code == 200:
                    health_ok = True
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1.0)

        if not health_ok:
            return {"ok": False, "stage": "health", "health_ok": False}

        # 2. Poll /ready until 200 (recording whether cold-start 503 was observed)
        ready_deadline = time.monotonic() + max(5.0, wait_ready_seconds)
        while time.monotonic() < ready_deadline:
            try:
                ready_resp = await client.get("/ready")
                if ready_resp.status_code == 200:
                    ready_ok = True
                    break
                if ready_resp.status_code == 503:
                    observed_cold_not_ready = True
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2.0)

        if not ready_ok:
            return {
                "ok": False,
                "stage": "readiness",
                "health_ok": health_ok,
                "observed_cold_not_ready": observed_cold_not_ready,
                "ready_ok": False,
            }

        # 3. Inspect /model
        model_resp = await client.get("/model")
        if model_resp.status_code == 200:
            model_profile = model_resp.json()

        # 4. Sync generation smoke test
        sync_resp = await client.post(
            "/v1/generate",
            json={"prompt": "Say 'compose ok' and nothing else.", "max_tokens": 16},
        )
        sync_ok = sync_resp.status_code == 200 and bool(sync_resp.json().get("generated_text"))

        # 5. Streaming SSE smoke test
        saw_done = False
        async with client.stream(
            "POST",
            "/v1/generate/stream",
            json={"prompt": "Count 1, 2, 3.", "max_tokens": 24, "temperature": 0.0},
            headers={"Accept": "text/event-stream"},
        ) as s_resp:
            if s_resp.status_code == 200:
                current_event = ""
                async for raw_line in s_resp.aiter_lines():
                    line = raw_line.rstrip("\r")
                    if line.startswith("event:"):
                        current_event = line[6:].strip()
                    elif line.startswith("data:"):
                        if current_event == "token":
                            stream_tokens += 1
                        elif current_event == "done":
                            saw_done = True
                            break
                        elif current_event == "error":
                            break
        stream_ok = stream_tokens >= 1 and saw_done

    return {
        "ok": health_ok and ready_ok and model_profile is not None and sync_ok and stream_ok,
        "health_ok": health_ok,
        "observed_cold_not_ready": observed_cold_not_ready,
        "ready_ok": ready_ok,
        "model_status": model_profile.get("status") if model_profile else None,
        "model_load_time_seconds": (
            model_profile.get("model_load_time_seconds") if model_profile else None
        ),
        "sync_ok": sync_ok,
        "stream_ok": stream_ok,
        "stream_tokens": stream_tokens,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint verifying Docker Compose lifecycle end-to-end."""
    args = _parse_args(argv)
    env_file = args.env_file

    cfg = _run_compose(env_file, ["config", "-q"])
    if cfg.returncode != 0:
        sys.stdout.write(
            json.dumps(
                {"ok": False, "stage": "compose_config", "stderr": cfg.stderr.strip()},
                indent=2,
            )
            + "\n"
        )
        return 1

    up_started = False
    try:
        if not args.skip_up:
            up = _run_compose(env_file, ["up", "-d", "--build"])
            if up.returncode != 0:
                sys.stdout.write(
                    json.dumps(
                        {"ok": False, "stage": "compose_up", "stderr": up.stderr.strip()},
                        indent=2,
                    )
                    + "\n"
                )
                return 1
            up_started = True

        flow_report = asyncio.run(_verify_http_flows(args.base_url, args.wait_ready_seconds))
    finally:
        shutdown_ok = True
        shutdown_stderr = ""
        if not args.keep_running and (up_started or args.skip_up):
            down = _run_compose(env_file, ["down"])
            shutdown_ok = down.returncode == 0
            shutdown_stderr = down.stderr.strip()

    ps_after = _run_compose(env_file, ["ps", "-q"]) if not args.keep_running else None
    remaining_containers = (
        [line for line in ps_after.stdout.splitlines() if line.strip()]
        if ps_after is not None and ps_after.returncode == 0
        else []
    )
    clean_shutdown = args.keep_running or (shutdown_ok and len(remaining_containers) == 0)

    overall_ok = bool(flow_report.get("ok")) and clean_shutdown
    report: dict[str, Any] = {
        "ok": overall_ok,
        "env_file": env_file,
        "base_url": args.base_url,
        "flows": flow_report,
        "shutdown": {
            "skipped": args.keep_running,
            "ok": clean_shutdown,
            "remaining_containers": remaining_containers,
            "stderr": shutdown_stderr or None,
        },
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
