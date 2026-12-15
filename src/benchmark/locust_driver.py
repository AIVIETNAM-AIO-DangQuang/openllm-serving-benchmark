"""Headless Locust 2.x closed-loop load driver with exact request-budget queue."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
from gevent.event import Event
from gevent.queue import Empty as QueueEmpty
from gevent.queue import Queue
from locust import User, constant, task
from locust.env import Environment
from locust.exception import StopUser

from src.benchmark.config import BenchmarkConfig, RawRequestRecord
from src.benchmark.sse_client import execute_benchmark_request

ClientFactory = Callable[[], httpx.Client]


def run_closed_loop_locust(
    config: BenchmarkConfig,
    *,
    client_factory: ClientFactory | None = None,
) -> list[RawRequestRecord]:
    """Execute exactly config.total_requests steady-state calls at concurrency C via Locust."""
    task_queue: Queue[tuple[int, str]] = Queue()
    prompt_count = len(config.prompts)
    for idx in range(config.total_requests):
        task_queue.put((idx, config.prompts[idx % prompt_count]))

    records: list[RawRequestRecord] = []
    completed = 0
    total_target = config.total_requests
    done_event = Event()

    def _default_factory() -> httpx.Client:
        return httpx.Client(base_url=config.target_base_url)

    make_client = client_factory if client_factory is not None else _default_factory

    class ClosedLoopBenchmarkUser(User):
        wait_time = constant(0)  # type: ignore[no-untyped-call]
        host = config.target_base_url

        def __init__(self, environment: Environment) -> None:
            super().__init__(environment)
            self._http_client: httpx.Client | None = None

        def on_start(self) -> None:
            self._http_client = make_client()

        def on_stop(self) -> None:
            if self._http_client is not None:
                self._http_client.close()
                self._http_client = None

        @task
        def execute_next_prompt(self) -> None:
            nonlocal completed
            try:
                req_index, prompt = task_queue.get_nowait()
            except QueueEmpty as exc:
                raise StopUser() from exc

            if self._http_client is None:
                self._http_client = make_client()

            record = execute_benchmark_request(
                client=self._http_client,
                request_index=req_index,
                phase="steady_state",
                prompt=prompt,
                generation_params=config.generation_params,
                stream=config.stream,
                timeout_seconds=config.request_timeout_seconds,
            )
            records.append(record)

            endpoint_name = "/v1/generate/stream" if config.stream else "/v1/generate"
            response_time_ms = (
                record.e2e_latency_ms
                if record.e2e_latency_ms is not None
                else max(0.0, (record.end_monotonic_s - record.dispatch_monotonic_s) * 1000.0)
            )
            exc_obj: Exception | None = (
                None if record.success else RuntimeError(record.error_message or "request_failed")
            )
            self.environment.events.request.fire(
                request_type="POST",
                name=endpoint_name,
                response_time=response_time_ms,
                response_length=record.completion_tokens or 0,
                exception=exc_obj,
                context={},
            )

            completed += 1
            if completed >= total_target:
                done_event.set()
                raise StopUser()

    env: Any = Environment(user_classes=[ClosedLoopBenchmarkUser], host=config.target_base_url)
    runner = env.create_local_runner()
    runner.start(user_count=config.concurrency, spawn_rate=config.concurrency)
    done_event.wait()
    runner.quit()

    records.sort(key=lambda rec: rec.request_index)
    return records
