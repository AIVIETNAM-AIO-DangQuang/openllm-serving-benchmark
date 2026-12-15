"""Live vLLM readiness and basic synchronous inference smoke verifier."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config.settings import Settings  # noqa: E402
from src.inference.base import InferenceError, InferenceGenerationParams  # noqa: E402
from src.inference.vllm_client import VLLMHttpClient  # noqa: E402
from src.monitoring.logging import configure_logging  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify live vLLM server reachability, model readiness, and sync generation."
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Override VLLM_BASE_URL (default: from Settings / .env, e.g. http://localhost:8000).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override MODEL_NAME (default: from Settings / .env).",
    )
    parser.add_argument(
        "--prompt",
        default="Explain Time To First Token (TTFT) in one concise sentence.",
        help="Prompt for the live smoke generation call.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
        help="Maximum tokens to generate in the smoke test (default: 64).",
    )
    parser.add_argument(
        "--wait-ready-seconds",
        type=float,
        default=0.0,
        help="Poll /health and /v1/models up to N seconds waiting for readiness (default: 0).",
    )
    return parser.parse_args(argv)


async def _run_verification(args: argparse.Namespace) -> int:
    overrides: dict[str, object] = {}
    if args.base_url:
        overrides["vllm_base_url"] = args.base_url
    if args.model:
        overrides["model_name"] = args.model

    settings = Settings(**overrides)  # type: ignore[arg-type]
    configure_logging(settings.log_level, stream=sys.stderr)

    client = VLLMHttpClient(settings)
    try:
        deadline = time.monotonic() + max(0.0, args.wait_ready_seconds)
        health = await client.check_readiness()
        while not health.ready and time.monotonic() < deadline:
            await asyncio.sleep(2.0)
            health = await client.check_readiness()

        profile = await client.get_model_profile()
        if not health.ready:
            output = {
                "ok": False,
                "stage": "readiness",
                "vllm_base_url": settings.vllm_base_url,
                "readiness": health.model_dump(),
                "model_profile": profile.model_dump(),
            }
            sys.stdout.write(json.dumps(output, indent=2) + "\n")
            return 1

        params = InferenceGenerationParams(
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            temperature=0.0,
            top_p=1.0,
        )
        request_id = f"smoke-{uuid.uuid4().hex[:8]}"
        try:
            result = await client.generate(params, request_id=request_id)
        except InferenceError as exc:
            output = {
                "ok": False,
                "stage": "generation",
                "request_id": request_id,
                "error_code": exc.error_code,
                "message": exc.message,
                "model_profile": profile.model_dump(),
            }
            sys.stdout.write(json.dumps(output, indent=2) + "\n")
            return 2

        output = {
            "ok": True,
            "request_id": request_id,
            "vllm_base_url": settings.vllm_base_url,
            "model_profile": profile.model_dump(),
            "generation": result.model_dump(),
        }
        sys.stdout.write(json.dumps(output, indent=2) + "\n")
        return 0
    finally:
        await client.aclose()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for live vLLM smoke verification."""
    args = _parse_args(argv)
    return asyncio.run(_run_verification(args))


if __name__ == "__main__":
    raise SystemExit(main())
