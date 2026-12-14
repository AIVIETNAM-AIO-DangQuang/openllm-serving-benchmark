"""Structured JSON logging configuration with request context and secret redaction."""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping
from typing import Any, TextIO

import structlog
from pydantic import SecretStr

REDACTED_VALUE = "[REDACTED]"
_EXACT_SENSITIVE_KEYS: frozenset[str] = frozenset({"token"})
_SENSITIVE_KEY_MARKERS: tuple[str, ...] = (
    "hf_token",
    "api_token",
    "auth_token",
    "access_token",
    "refresh_token",
    "bearer_token",
    "secret",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
)


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    if lowered in _EXACT_SENSITIVE_KEYS:
        return True
    return any(marker in lowered for marker in _SENSITIVE_KEY_MARKERS)


def _redact_value(value: Any) -> Any:
    if isinstance(value, SecretStr):
        return REDACTED_VALUE
    if isinstance(value, Mapping):
        return {
            k: REDACTED_VALUE if isinstance(k, str) and _is_sensitive_key(k) else _redact_value(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item) for item in value)
    return value


def redact_sensitive_fields(
    _logger: Any,
    _method_name: str,
    event_dict: structlog.typing.EventDict,
) -> structlog.typing.EventDict:
    """Structlog processor that masks secrets and sensitive keys recursively."""
    sanitized: structlog.typing.EventDict = {}
    for key, value in event_dict.items():
        if _is_sensitive_key(key):
            sanitized[key] = REDACTED_VALUE
        else:
            sanitized[key] = _redact_value(value)
    return sanitized


def configure_logging(log_level: str = "INFO", stream: TextIO | None = None) -> None:
    """Configure stdlib logging and structlog to emit structured JSON lines."""
    normalized_level = getattr(logging, log_level.upper(), logging.INFO)
    target_stream = stream if stream is not None else sys.stdout

    shared_processors: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
        redact_sensitive_fields,
        structlog.processors.format_exc_info,
    ]

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(),
        ],
    )

    handler = logging.StreamHandler(target_stream)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(normalized_level)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )


def bind_request_context(**kwargs: Any) -> None:
    """Bind per-request structured fields (such as request_id) into contextvars."""
    structlog.contextvars.bind_contextvars(**kwargs)


def clear_request_context() -> None:
    """Clear all contextvars bound for the current request lifecycle."""
    structlog.contextvars.clear_contextvars()


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a structured logger bound to the given module or component name."""
    logger: structlog.stdlib.BoundLogger = structlog.stdlib.get_logger(name)
    return logger
