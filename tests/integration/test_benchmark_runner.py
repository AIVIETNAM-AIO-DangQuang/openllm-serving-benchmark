"""End-to-end mocked integration test for warm-up -> closed-loop Locust -> JSON export."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from src.benchmark.config import BenchmarkArtifact, BenchmarkConfig, HardwareMetadata
from src.benchmark.runner import run_benchmark
from src.config.settings import Settings
from src.gateway.schemas import ModelProfileResponse


def _sse_success_body(request_id: str, model: str) -> bytes:
    events = [
        ("token", {"request_id": request_id, "index": 0, "delta": "Hello"}),
        ("token", {"request_id": request_id, "index": 1, "delta": " world"}),
        (
            "done",
            {
                "request_id": request_id,
                "model": model,
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                "latency_ms": 25.0,
            },
        ),
    ]
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode(
        "utf-8"
    )


@pytest.mark.integration
def test_benchmark_runner_executes_warmup_and_closed_loop_locust_with_mixed_outcomes(
    tmp_path: Path,
    test_settings: Settings,
) -> None:
    base_url = "http://gateway.bench.test"
    profile = ModelProfileResponse(
        model_id=test_settings.model_name,
        model_revision="main",
        status="ready",
        model_load_time_seconds=18.2,
        gpu_device="NVIDIA GeForce RTX 3060 Laptop GPU",
        serving_config=test_settings.to_serving_config_snapshot(),
    )

    config = BenchmarkConfig(
        scenario_name="mock-c2-mixed",
        target_base_url=base_url,
        concurrency=2,
        warmup_requests=2,
        total_requests=6,
        stream=True,
        prompts=["Prompt A", "Prompt B"],
        generation_params={"max_tokens": 32, "temperature": 0.0},
        request_timeout_seconds=5.0,
        hardware_override=HardwareMetadata(
            gpu_name="NVIDIA GeForce RTX 3060 Laptop GPU",
            gpu_vram_mib=6144,
            os_info="TestOS",
            metadata_source="config_override",
        ),
        output_dir=str(tmp_path),
    )

    # 2 warmup successes + 4 steady successes + 1 HTTP 503 + 1 timeout = 8 total calls
    stream_responses: list[httpx.Response | Exception] = [
        httpx.Response(200, content=_sse_success_body("w-0", test_settings.model_name)),
        httpx.Response(200, content=_sse_success_body("w-1", test_settings.model_name)),
        httpx.Response(200, content=_sse_success_body("s-0", test_settings.model_name)),
        httpx.Response(200, content=_sse_success_body("s-1", test_settings.model_name)),
        httpx.Response(503, json={"error_code": "MODEL_NOT_READY", "message": "busy"}),
        httpx.ReadTimeout("simulated timeout"),
        httpx.Response(200, content=_sse_success_body("s-4", test_settings.model_name)),
        httpx.Response(200, content=_sse_success_body("s-5", test_settings.model_name)),
    ]

    with respx.mock(base_url=base_url, assert_all_called=False) as router:
        router.get("/ready").mock(return_value=httpx.Response(200, json={"status": "ready"}))
        router.get("/model").mock(
            return_value=httpx.Response(200, json=profile.model_dump(mode="json"))
        )
        router.post("/v1/generate/stream").mock(side_effect=stream_responses)

        artifact, out_path = run_benchmark(config)

    assert out_path.exists()
    reloaded = BenchmarkArtifact.model_validate_json(out_path.read_text(encoding="utf-8"))

    assert reloaded.schema_version == "1.0.0"
    assert reloaded.metadata.hardware.metadata_source == "config_override"
    assert reloaded.metadata.model_load_time_seconds == pytest.approx(18.2)

    warmup_recs = [r for r in reloaded.raw_records if r.phase == "warmup"]
    steady_recs = [r for r in reloaded.raw_records if r.phase == "steady_state"]
    assert len(warmup_recs) == 2
    assert len(steady_recs) == 6

    assert reloaded.summary.total_requests == 6
    assert reloaded.summary.successful_requests == 4
    assert reloaded.summary.failed_requests == 2
    assert reloaded.summary.timeout_requests == 1
    assert reloaded.summary.error_breakdown == {"timeout": 1, "upstream_unavailable": 1}
    assert reloaded.summary.ttft.count == 4
    assert reloaded.summary.e2e_latency.count == 4
    assert reloaded.summary.itl.count == 4
    assert reloaded.summary.output_tokens_per_second is not None
    assert reloaded.summary.aggregate_throughput_tokens_per_second is not None
    assert artifact.metadata.run_id == reloaded.metadata.run_id
