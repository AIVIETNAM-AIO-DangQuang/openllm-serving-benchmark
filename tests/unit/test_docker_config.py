"""Static compliance unit tests for Dockerfile, .dockerignore, and docker-compose.yml."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.mark.unit
def test_dockerfile_uses_pinned_slim_python_non_root_and_single_uvicorn_worker() -> None:
    dockerfile = REPO_ROOT / "Dockerfile"
    assert dockerfile.exists()
    content = dockerfile.read_text(encoding="utf-8")

    assert "FROM python:3.11.9-slim AS builder" in content
    assert "FROM python:3.11.9-slim AS runtime" in content
    assert "COPY requirements.txt" in content
    assert "USER appuser" in content
    assert "EXPOSE 8080" in content
    assert "HEALTHCHECK" in content
    assert "http://127.0.0.1:8080/health" in content
    assert '"--workers", "1"' in content
    assert '"--factory"' in content
    assert ":latest" not in content


@pytest.mark.unit
def test_dockerignore_excludes_secrets_git_venv_and_tests() -> None:
    dockerignore = REPO_ROOT / ".dockerignore"
    assert dockerignore.exists()
    lines = {line.strip() for line in dockerignore.read_text(encoding="utf-8").splitlines()}

    for required in {".env", ".env.*", ".git/", ".venv/", "tests/", "__pycache__/"}:
        assert required in lines


@pytest.mark.unit
def test_docker_compose_defines_core_serving_topology_and_guardrails() -> None:
    compose_path = REPO_ROOT / "docker-compose.yml"
    assert compose_path.exists()
    raw = compose_path.read_text(encoding="utf-8")
    data: dict[str, Any] = yaml.safe_load(raw)

    assert "openllm-net" in data["networks"]
    assert data["networks"]["openllm-net"]["driver"] == "bridge"
    assert "hf_cache" in data["volumes"]

    services = data["services"]
    assert {"vllm", "api-gateway"}.issubset(services.keys())

    # vLLM service verification
    vllm = services["vllm"]
    assert "vllm/vllm-openai:v0.7.3" in str(vllm["image"])
    assert ":latest" not in str(vllm["image"])
    assert vllm["ipc"] == "host"
    assert "ports" not in vllm
    assert "openllm-net" in vllm["networks"]
    assert "hf_cache:/root/.cache/huggingface" in vllm["volumes"]
    assert "healthcheck" in vllm
    assert vllm["healthcheck"]["start_period"] == "120s"

    devices = vllm["deploy"]["resources"]["reservations"]["devices"]
    assert any(
        dev.get("driver") == "nvidia" and "gpu" in dev.get("capabilities", []) for dev in devices
    )

    # API Gateway service verification
    gw = services["api-gateway"]
    assert gw["build"]["dockerfile"] == "Dockerfile"
    assert gw["mem_limit"] == "512m"
    assert "openllm-net" in gw["networks"]
    assert gw["depends_on"]["vllm"]["condition"] == "service_started"
    assert "healthcheck" in gw
    assert "HF_TOKEN" not in gw["environment"]
    assert "http://vllm:8000" in str(gw["environment"]["VLLM_BASE_URL"])


@pytest.mark.unit
def test_monitoring_profile_configures_prometheus_and_optional_grafana() -> None:
    import json

    compose_data: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    )
    services = compose_data["services"]

    prom = services["prometheus"]
    assert prom["image"] == "prom/prometheus:v2.55.1"
    assert "monitoring" in prom["profiles"]
    assert "openllm-net" in prom["networks"]

    graf = services["grafana"]
    assert graf["image"] == "grafana/grafana:11.3.1"
    assert "monitoring" in graf["profiles"]
    assert "openllm-net" in graf["networks"]

    prom_cfg: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / "deploy/monitoring/prometheus.yml").read_text(encoding="utf-8")
    )
    targets = [
        target
        for job in prom_cfg["scrape_configs"]
        for static in job["static_configs"]
        for target in static["targets"]
    ]
    assert "api-gateway:8080" in targets
    assert "vllm:8000" in targets

    dashboard_path = REPO_ROOT / "deploy/monitoring/grafana/dashboards/openllm-overview.json"
    dashboard = json.loads(dashboard_path.read_text(encoding="utf-8"))
    assert dashboard["title"] == "OpenLLM Serving & Benchmark Overview"
    assert len(dashboard["panels"]) >= 6


@pytest.mark.unit
def test_docker_files_contain_no_hardcoded_secrets() -> None:
    secret_pattern = re.compile(r"(hf_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{10,})")
    for filename in ("Dockerfile", "docker-compose.yml"):
        text = (REPO_ROOT / filename).read_text(encoding="utf-8")
        assert not secret_pattern.search(text), f"Potential hardcoded secret found in {filename}"
