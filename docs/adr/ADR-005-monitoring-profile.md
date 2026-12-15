# ADR-005: Prometheus + Optional Grafana Monitoring Profile

- **Status**: Accepted
- **Date**: 2026-12-14

## Context

Production LLMOps requires visibility into both API Gateway health (RPS, errors, timeouts, in-flight requests, TTFT) and vLLM engine internals (GPU KV-cache usage, running/waiting queues, preemptions), without bloating minimal single-command MVP deployments with heavy mandatory visualization stacks.

## Decision

Instrument `api-gateway` with an isolated `prometheus-client` `CollectorRegistry` exposed at `GET /metrics`, and configure Prometheus (`prom/prometheus:v2.55.1`) plus optional Grafana (`grafana/grafana:11.3.1` with provisioned datasource and starter dashboard) under Docker Compose `profiles: ["monitoring"]` scraping both `api-gateway:8080/metrics` and `vllm:8000/metrics`.

## Consequences & Trade-offs

- **Pros**: Core serving stack remains 2 containers (`vllm` + `api-gateway`); full Prometheus + Grafana observability activates with a single `--profile monitoring` flag; zero metric duplication of vLLM internals; isolated registry keeps tests deterministic.
- **Cons**: Dedicated NVIDIA hardware exporter (`dcgm-exporter`) is deferred post-MVP (GPU hardware context is captured via vLLM KV-cache metrics and host `nvidia-smi` during benchmarks).
