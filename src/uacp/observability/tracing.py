"""Distributed tracing primitives, Span model, and context management."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


def _utc_now() -> datetime:
    """Return timezone-aware current UTC datetime."""
    return datetime.now(UTC)


class Span(BaseModel):
    """Pydantic v2 model representing an individual execution span in a distributed trace."""

    trace_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex, description="Root trace identifier."
    )
    span_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex[:16], description="Unique span identifier."
    )
    parent_id: str | None = Field(default=None, description="Parent span identifier if nested.")
    name: str = Field(..., description="Logical operation name (e.g. 'router.send').")
    start_time: datetime = Field(default_factory=_utc_now, description="UTC start timestamp.")
    end_time: datetime | None = Field(default=None, description="UTC completion timestamp.")
    duration_ms: float | None = Field(
        default=None, description="Execution duration in milliseconds."
    )
    attributes: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary span attributes/metadata.",
    )
    status: Literal["ok", "error"] = Field(default="ok", description="Span outcome status.")
    error: str | None = Field(default=None, description="Error message if status is error.")

    def set_attribute(self, key: str, value: Any) -> None:
        """Set a single attribute on the span."""
        self.attributes[key] = value

    def set_attributes(self, **kwargs: Any) -> None:
        """Batch set attributes on the span."""
        self.attributes.update(kwargs)

    def finish(
        self,
        status: Literal["ok", "error"] = "ok",
        error: str | None = None,
    ) -> None:
        """Mark span as finished and calculate duration."""
        if self.end_time is None:
            self.end_time = _utc_now()
            self.duration_ms = max(
                0.0,
                (self.end_time - self.start_time).total_seconds() * 1000.0,
            )
        self.status = status
        if error is not None:
            self.error = error


# ── Context Variables (Zero Global Mutable State) ───────────────────────────

_CURRENT_TRACE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "uacp_trace_id", default=None
)
_SPAN_STACK: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "uacp_span_stack", default=()
)
_ATTACHED_WHITEBOARD: contextvars.ContextVar[Any | None] = contextvars.ContextVar(
    "uacp_wb", default=None
)
_ATTACHED_SESSION_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "uacp_wb_session", default=None
)
_JSONL_SINK_PATH: contextvars.ContextVar[Path | None] = contextvars.ContextVar(
    "uacp_jsonl_path", default=None
)
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def set_trace_context(
    trace_id: str | None = None,
    whiteboard: Any | None = None,
    session_id: str | None = None,
    jsonl_path: Path | str | None = None,
) -> None:
    """Set active trace context, whiteboard persistence sink, and JSONL path."""
    if trace_id is not None:
        _CURRENT_TRACE_ID.set(trace_id)
    if whiteboard is not None:
        _ATTACHED_WHITEBOARD.set(whiteboard)
    if session_id is not None:
        _ATTACHED_SESSION_ID.set(session_id)
    if jsonl_path is not None:
        _JSONL_SINK_PATH.set(Path(jsonl_path))


def get_current_trace_id() -> str | None:
    """Return currently active trace ID if set."""
    return _CURRENT_TRACE_ID.get()


def get_current_span_id() -> str | None:
    """Return current parent span ID from top of the stack if active."""
    stack = _SPAN_STACK.get()
    return stack[-1] if stack else None


class SpanContext:
    """Dual-mode sync/async context manager for recording spans."""

    def __init__(self, name: str, attributes: dict[str, Any]) -> None:
        self.name = name
        self.raw_attributes = attributes
        self.span_obj: Span | None = None
        self._token_trace: contextvars.Token[str | None] | None = None
        self._token_stack: contextvars.Token[tuple[str, ...]] | None = None
        self._is_async: bool = False

    def _start(self) -> Span:
        trace_id = _CURRENT_TRACE_ID.get()
        if not trace_id:
            trace_id = uuid.uuid4().hex
            self._token_trace = _CURRENT_TRACE_ID.set(trace_id)

        stack = _SPAN_STACK.get()
        parent_id = stack[-1] if stack else None
        span_id = uuid.uuid4().hex[:16]

        self._token_stack = _SPAN_STACK.set((*stack, span_id))

        from uacp.observability.logging import scrub_data

        scrubbed = scrub_data(dict(self.raw_attributes))
        scrubbed_dict = scrubbed if isinstance(scrubbed, dict) else {}

        self.span_obj = Span(
            trace_id=trace_id,
            span_id=span_id,
            parent_id=parent_id,
            name=self.name,
            attributes=scrubbed_dict,
        )
        return self.span_obj

    def _finish(self, exc_val: Any) -> None:
        if self.span_obj is None:
            return

        from uacp.observability.logging import scrub_data, scrub_string

        # Re-scrub attributes in case new attributes were attached dynamically
        scrubbed = scrub_data(self.span_obj.attributes)
        self.span_obj.attributes = scrubbed if isinstance(scrubbed, dict) else {}

        if exc_val is not None:
            self.span_obj.finish(status="error", error=scrub_string(str(exc_val)))
        else:
            self.span_obj.finish(status="ok")

        # Pop stack
        stack = _SPAN_STACK.get()
        if stack:
            _SPAN_STACK.set(stack[:-1])

        if self._token_trace is not None:
            _CURRENT_TRACE_ID.reset(self._token_trace)

        self._persist(self.span_obj, persist_wb=not self._is_async)

    def _persist(self, s: Span, persist_wb: bool = True) -> None:
        # 1. JSONL sink persistence
        sink_path = _JSONL_SINK_PATH.get()
        if sink_path is not None:
            try:
                sink_path.parent.mkdir(parents=True, exist_ok=True)
                with sink_path.open("a", encoding="utf-8") as f:
                    f.write(s.model_dump_json() + "\n")
            except Exception:
                pass

        # 2. Whiteboard event persistence (sync fallback)
        if persist_wb:
            wb = _ATTACHED_WHITEBOARD.get()
            sid = _ATTACHED_SESSION_ID.get()
            if wb is not None and sid is not None:
                with contextlib.suppress(Exception):
                    event_payload = {
                        "event_type": "trace.span",
                        "data": s.model_dump(mode="json"),
                    }
                    try:
                        loop = asyncio.get_running_loop()
                        t = loop.create_task(wb.append_event(sid, event_payload))
                        _BACKGROUND_TASKS.add(t)
                        t.add_done_callback(_BACKGROUND_TASKS.discard)
                    except RuntimeError:
                        asyncio.run(wb.append_event(sid, event_payload))

    def __enter__(self) -> Span:
        self._is_async = False
        return self._start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._finish(exc_val)

    async def __aenter__(self) -> Span:
        self._is_async = True
        return self._start()

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._finish(exc_val)
        wb = _ATTACHED_WHITEBOARD.get()
        sid = _ATTACHED_SESSION_ID.get()
        if wb is not None and sid is not None and self.span_obj is not None:
            with contextlib.suppress(Exception):
                event_payload = {
                    "event_type": "trace.span",
                    "data": self.span_obj.model_dump(mode="json"),
                }
                await wb.append_event(sid, event_payload)


def span(name: str, **attributes: Any) -> SpanContext:
    """Create a new SpanContext manager (supports with and async with)."""
    return SpanContext(name, attributes)


# ── Loading & Hierarchy Helpers ─────────────────────────────────────────────


def load_spans_from_jsonl(path: str | Path) -> list[Span]:
    """Load and parse spans from a JSONL file."""
    p = Path(path)
    if not p.is_file():
        return []

    spans: list[Span] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                with contextlib.suppress(Exception):
                    spans.append(Span.model_validate_json(line_str))
    return spans


def load_spans_from_whiteboard_events(events: list[Any]) -> list[Span]:
    """Extract and parse spans recorded in Whiteboard session events."""
    spans: list[Span] = []
    for ev in events:
        event_type = getattr(ev, "event_type", None) or (
            ev.get("event_type") if isinstance(ev, dict) else None
        )
        if event_type == "trace.span":
            raw_data = getattr(ev, "data", None) or (
                ev.get("data") if isinstance(ev, dict) else None
            )
            if isinstance(raw_data, str):
                try:
                    raw_data = json.loads(raw_data)
                except Exception:
                    continue
            if isinstance(raw_data, dict):
                with contextlib.suppress(Exception):
                    spans.append(Span.model_validate(raw_data))
    return spans


def build_span_hierarchy(spans: list[Span]) -> list[dict[str, Any]]:
    """Build a nested tree representation of spans based on parent_id relationships."""
    by_id: dict[str, dict[str, Any]] = {}
    roots: list[dict[str, Any]] = []

    for s in spans:
        by_id[s.span_id] = {"span": s, "children": []}

    for s in spans:
        node = by_id[s.span_id]
        if s.parent_id and s.parent_id in by_id:
            by_id[s.parent_id]["children"].append(node)
        else:
            roots.append(node)

    return roots
