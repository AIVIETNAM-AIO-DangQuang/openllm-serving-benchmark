"""Prometheus operational metrics registry for the OpenLLM API Gateway."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

REQUEST_DURATION_BUCKETS: tuple[float, ...] = (
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
)
TTFT_BUCKETS: tuple[float, ...] = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


class GatewayMetrics:
    """Isolated Prometheus CollectorRegistry holding all 7 bounded-cardinality gateway metrics."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()

        self.requests_total = Counter(
            "gateway_requests_total",
            "Total HTTP inference requests processed by the API Gateway.",
            labelnames=("endpoint", "method", "status_code", "stream", "outcome"),
            registry=self.registry,
        )
        self.requests_in_flight = Gauge(
            "gateway_requests_in_flight",
            "Current number of in-flight inference requests.",
            labelnames=("endpoint", "stream"),
            registry=self.registry,
        )
        self.request_duration_seconds = Histogram(
            "gateway_request_duration_seconds",
            "End-to-end gateway request duration in seconds.",
            labelnames=("endpoint", "stream"),
            buckets=REQUEST_DURATION_BUCKETS,
            registry=self.registry,
        )
        self.ttft_seconds = Histogram(
            "gateway_ttft_seconds",
            "Gateway-observed Time To First Token in seconds for streaming requests.",
            buckets=TTFT_BUCKETS,
            registry=self.registry,
        )
        self.upstream_errors_total = Counter(
            "gateway_upstream_errors_total",
            "Total upstream inference errors classified by error_type.",
            labelnames=("error_type",),
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "gateway_tokens_total",
            "Total prompt and completion tokens observed by the API Gateway.",
            labelnames=("direction",),
            registry=self.registry,
        )
        self.model_ready = Gauge(
            "gateway_model_ready",
            "Upstream model readiness state (1.0 = ready, 0.0 = not ready).",
            registry=self.registry,
        )
        self.model_ready.set(0.0)

    def inc_in_flight(self, *, endpoint: str, stream: bool) -> None:
        self.requests_in_flight.labels(endpoint=endpoint, stream=str(stream).lower()).inc()

    def dec_in_flight(self, *, endpoint: str, stream: bool) -> None:
        self.requests_in_flight.labels(endpoint=endpoint, stream=str(stream).lower()).dec()

    def record_request(
        self,
        *,
        endpoint: str,
        method: str,
        status_code: int,
        stream: bool,
        outcome: str,
        duration_seconds: float,
    ) -> None:
        stream_label = str(stream).lower()
        self.requests_total.labels(
            endpoint=endpoint,
            method=method.upper(),
            status_code=str(status_code),
            stream=stream_label,
            outcome=outcome,
        ).inc()
        self.request_duration_seconds.labels(
            endpoint=endpoint,
            stream=stream_label,
        ).observe(max(0.0, duration_seconds))

    def observe_ttft(self, ttft_seconds: float) -> None:
        self.ttft_seconds.observe(max(0.0, ttft_seconds))

    def record_upstream_error(self, error_type: str) -> None:
        self.upstream_errors_total.labels(error_type=error_type).inc()

    def record_tokens(
        self,
        *,
        prompt_tokens: int | None,
        completion_tokens: int | None,
    ) -> None:
        if prompt_tokens is not None and prompt_tokens > 0:
            self.tokens_total.labels(direction="prompt").inc(prompt_tokens)
        if completion_tokens is not None and completion_tokens > 0:
            self.tokens_total.labels(direction="completion").inc(completion_tokens)

    def set_model_ready(self, *, ready: bool) -> None:
        self.model_ready.set(1.0 if ready else 0.0)

    def render_prometheus(self) -> tuple[bytes, str]:
        """Return serialized Prometheus exposition payload and Content-Type header."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
