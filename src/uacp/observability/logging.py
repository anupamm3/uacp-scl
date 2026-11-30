"""Structured logging configuration (structlog) with secret scrubbing and context binding."""

from __future__ import annotations

import contextvars
import logging
import os
import re
from collections.abc import MutableMapping
from typing import Any, cast

import structlog

# ── Context Variables ───────────────────────────────────────────────────────

_LOG_SESSION_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "uacp_log_session_id", default=None
)
_LOG_TRACE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "uacp_log_trace_id", default=None
)
_LOG_AGENT_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "uacp_log_agent_id", default=None
)


def bind_context(
    session_id: str | None = None,
    trace_id: str | None = None,
    agent_id: str | None = None,
) -> None:
    """Bind contextual tracking metadata to current async/thread execution context."""
    if session_id is not None:
        _LOG_SESSION_ID.set(session_id)
    if trace_id is not None:
        _LOG_TRACE_ID.set(trace_id)
    if agent_id is not None:
        _LOG_AGENT_ID.set(agent_id)


def clear_context() -> None:
    """Reset contextual logging metadata."""
    _LOG_SESSION_ID.set(None)
    _LOG_TRACE_ID.set(None)
    _LOG_AGENT_ID.set(None)


# ── Secret Scrubbing ────────────────────────────────────────────────────────

_SENSITIVE_KEY_NAMES: frozenset[str] = frozenset(
    {
        "auth",
        "authorization",
        "password",
        "secret",
        "token",
        "api_key",
        "apikey",
        "access_token",
        "refresh_token",
        "private_key",
        "x-uacp-secret",
    }
)

_SENSITIVE_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "token",
    "credential",
    "bearer",
    "x-uacp-secret",
    "authorization",
)


def is_sensitive_key(key: str) -> bool:
    """Return True if key or header name represents a sensitive credential."""
    k_lower = key.lower()
    if k_lower in _SENSITIVE_KEY_NAMES:
        return True
    return any(sub in k_lower for sub in _SENSITIVE_SUBSTRINGS)

_KNOWN_SECRET_PATTERNS = [
    re.compile(r"Bearer\s+[A-Za-z0-9_\-\.=]+", re.IGNORECASE),
    re.compile(r"AIza[0-9A-Za-z-_]{35}"),
    re.compile(r"gsk_[0-9A-Za-z]{48}"),
    re.compile(r"sk-[0-9A-Za-z]{32,}"),
]


def _get_known_secrets() -> set[str]:
    """Retrieve secret strings from environment variables."""
    secrets: set[str] = set()
    env_vars = [
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "UACP_SERVER_SECRET",
    ]
    for k in env_vars:
        v = os.environ.get(k, "").strip()
        if v and len(v) >= 4:
            secrets.add(v)
    return secrets


def scrub_string(value: str) -> str:
    """Redact sensitive credentials, regex patterns, and known secrets from string."""
    if not isinstance(value, str):
        return value

    result = value

    # 1. Redact known secrets from environment
    for secret in _get_known_secrets():
        if secret in result:
            result = result.replace(secret, "[REDACTED]")

    # 2. Redact regex patterns
    for pat in _KNOWN_SECRET_PATTERNS:
        result = pat.sub("[REDACTED]", result)

    # 3. Canary pattern fallback
    if "CANARY_SECRET" in result:
        result = re.sub(r"CANARY_SECRET[A-Za-z0-9_\-]+", "[REDACTED]", result)

    return result


def scrub_data(obj: Any) -> Any:
    """Recursively redact secrets from dictionaries, lists, tuples, and strings."""
    if isinstance(obj, dict):
        scrubbed: dict[str, Any] = {}
        for k, v in obj.items():
            if is_sensitive_key(str(k)):
                scrubbed[k] = "[REDACTED]"
            else:
                scrubbed[k] = scrub_data(v)
        return scrubbed
    elif isinstance(obj, list):
        return [scrub_data(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(scrub_data(item) for item in obj)
    elif isinstance(obj, str):
        return scrub_string(obj)
    elif isinstance(obj, Exception):
        return scrub_string(str(obj))
    return obj


def scrub_secrets(
    logger: Any,
    method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Structlog processor that scrubs sensitive secrets from log event dictionaries."""
    res = scrub_data(dict(event_dict))
    if isinstance(res, dict):
        event_dict.clear()
        event_dict.update(res)
    return event_dict


def inject_uacp_context(
    logger: Any,
    method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Structlog processor that injects session_id, trace_id, and agent_id from context."""
    from uacp.observability.tracing import get_current_trace_id

    sid = _LOG_SESSION_ID.get()
    tid = _LOG_TRACE_ID.get() or get_current_trace_id()
    aid = _LOG_AGENT_ID.get()

    if sid and "session_id" not in event_dict:
        event_dict["session_id"] = sid
    if tid and "trace_id" not in event_dict:
        event_dict["trace_id"] = tid
    if aid and "agent_id" not in event_dict:
        event_dict["agent_id"] = aid

    return event_dict


def configure_logging(level: str = "INFO", json_output: bool = True) -> None:
    """Configure structlog processing pipeline with context injection and secret scrubbing."""
    logging_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(level=logging_level, format="%(message)s")

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        inject_uacp_context,
        scrub_secrets,
    ]

    renderer: structlog.types.Processor
    if json_output:
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer()

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(logging_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str | None = None) -> structlog.BoundLogger:
    """Return configured structlog logger instance."""
    return cast(structlog.BoundLogger, structlog.get_logger(name))
