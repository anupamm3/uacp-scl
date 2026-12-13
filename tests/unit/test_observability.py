"""Unit tests for distributed tracing, structured logging, secret scrubbing, and quota tracking."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from frontend.helpers import (
    calculate_trace_summary,
    format_quota_progress,
    format_spans_for_tree,
)
from typer.testing import CliRunner

from uacp.cli import uacp_app
from uacp.memory.whiteboard.client import WhiteboardClient
from uacp.memory.whiteboard.inmem_backend import InMemoryWhiteboardBackend
from uacp.observability.logging import (
    bind_context,
    clear_context,
    inject_uacp_context,
    scrub_data,
    scrub_secrets,
    scrub_string,
)
from uacp.observability.quota import QuotaReport, QuotaReporter
from uacp.observability.tracing import (
    Span,
    build_span_hierarchy,
    get_current_span_id,
    get_current_trace_id,
    load_spans_from_jsonl,
    load_spans_from_whiteboard_events,
    set_trace_context,
    span,
)
from uacp.protocol.messages import Intent, Party, UACPMessage
from uacp.protocol.router import Router
from uacp.protocol.transport.inproc import InProcessTransport

# ── 1. Span Model & Context Manager ─────────────────────────────────────────


def test_span_model_defaults() -> None:
    s = Span(name="test.span")
    assert s.name == "test.span"
    assert s.trace_id != ""
    assert s.span_id != ""
    assert s.parent_id is None
    assert s.status == "ok"
    assert s.duration_ms is None

    s.finish(status="ok")
    assert s.duration_ms is not None
    assert s.duration_ms >= 0.0


def test_sync_span_nesting() -> None:
    parent_id = None
    child_id = None
    captured_parent_of_child = None

    with span("root_op", user="alice") as s_root:
        parent_id = s_root.span_id
        assert get_current_span_id() == parent_id
        assert get_current_trace_id() == s_root.trace_id

        with span("child_op", step=1) as s_child:
            child_id = s_child.span_id
            captured_parent_of_child = s_child.parent_id
            assert captured_parent_of_child == parent_id
            assert s_child.trace_id == s_root.trace_id
            assert get_current_span_id() == child_id

        # Back to parent
        assert get_current_span_id() == parent_id

    assert parent_id is not None
    assert captured_parent_of_child == parent_id
    assert get_current_span_id() is None


@pytest.mark.asyncio
async def test_async_span_nesting() -> None:
    async with span("async_root") as s_root:
        root_id = s_root.span_id
        async with span("async_child") as s_child:
            assert s_child.parent_id == root_id
            assert s_child.trace_id == s_root.trace_id


def test_span_exception_recording() -> None:
    canary_secret = "CANARY_SECRET_KEY_12345"

    with pytest.raises(RuntimeError), span("failing_op") as s:
        raise RuntimeError(f"Database error with token {canary_secret}")

    assert s.status == "error"
    assert s.error is not None
    assert canary_secret not in s.error
    assert "[REDACTED]" in s.error


# ── 2. JSONL Sink & Persistence ──────────────────────────────────────────────


def test_jsonl_sink_and_loading(tmp_path: Path) -> None:
    sink_file = tmp_path / "traces.jsonl"
    set_trace_context(jsonl_path=sink_file)

    try:
        with span("parent_task", task_id="T1"), span("child_subtask", sub_id="S1"):
            pass

        assert sink_file.is_file()
        spans = load_spans_from_jsonl(sink_file)
        assert len(spans) == 2

        hierarchy = build_span_hierarchy(spans)
        assert len(hierarchy) == 1
        root_node = hierarchy[0]
        assert root_node["span"].name == "parent_task"
        assert len(root_node["children"]) == 1
        assert root_node["children"][0]["span"].name == "child_subtask"
    finally:
        set_trace_context(jsonl_path=None)


@pytest.mark.asyncio
async def test_whiteboard_span_persistence() -> None:
    wb = InMemoryWhiteboardBackend()
    session_id = await wb.create_session(ttl_s=3600.0)
    set_trace_context(whiteboard=wb, session_id=session_id)

    try:
        async with span("wb_span", item="A"):
            pass

        events = await wb.events(session_id)
        spans = load_spans_from_whiteboard_events(events)
        assert len(spans) == 1
        assert spans[0].name == "wb_span"
        assert spans[0].attributes.get("item") == "A"
    finally:
        set_trace_context(whiteboard=None, session_id=None)


# ── 3. Secret Scrubbing ─────────────────────────────────────────────────────


def test_secret_scrubbing_canary() -> None:
    canary = "CANARY_SECRET_KEY_12345"

    raw_text = f"Failed to authenticate with api_key={canary} and bearer eyJhbGciOi"
    scrubbed = scrub_string(raw_text)
    assert canary not in scrubbed
    assert "[REDACTED]" in scrubbed

    nested = {
        "api_key": canary,
        "config": {
            "token": canary,
            "normal_data": "hello",
            "url": f"https://api.example.com?secret={canary}&other=1",
        },
        "headers": [f"Bearer {canary}"],
    }
    scrubbed_dict = scrub_data(nested)
    assert isinstance(scrubbed_dict, dict)
    assert scrubbed_dict["api_key"] == "[REDACTED]"
    assert scrubbed_dict["config"]["token"] == "[REDACTED]"
    assert scrubbed_dict["config"]["normal_data"] == "hello"
    assert canary not in scrubbed_dict["config"]["url"]
    assert canary not in scrubbed_dict["headers"][0]


def test_structlog_processor_scrubbing() -> None:
    canary = "CANARY_SECRET_KEY_12345"
    logger = logging.getLogger("test_logger")

    event_dict: dict[str, Any] = {
        "event": f"Connecting with token {canary}",
        "credentials": {"token": canary},
        "user": "bob",
    }
    result = scrub_secrets(logger, "info", event_dict)

    assert canary not in result["event"]
    assert canary not in str(result["credentials"])
    assert result["user"] == "bob"


def test_logging_contextvars_binding() -> None:
    logger = logging.getLogger("test_logger")
    bind_context(session_id="sess-99", agent_id="alpha-agent")

    event_dict: dict[str, Any] = {"event": "Agent started"}
    injected = inject_uacp_context(logger, "info", event_dict)

    assert injected["session_id"] == "sess-99"
    assert injected["agent_id"] == "alpha-agent"

    clear_context()
    cleared = inject_uacp_context(logger, "info", {"event": "Cleaned"})
    assert "session_id" not in cleared
    assert "agent_id" not in cleared


# ── 4. Quota Tracking & Reporting ────────────────────────────────────────────


def test_quota_reporter_calculations() -> None:
    reporter = QuotaReporter(warning_threshold=0.8)

    # Record usage for alpha_default (Gemini gemini-3.1-flash-lite: rpm 15, tpm 250000, rpd 500)
    reporter.record_usage("alpha_default", input_tokens=500, output_tokens=100, requests=5)

    rep = reporter.get_report("alpha_default")
    assert rep.alias == "alpha_default"
    assert rep.requests_used == 5
    assert rep.tokens_used == 600
    assert rep.requests_per_minute_limit == 15
    assert rep.rpm_percent == round((5 / 15) * 100.0, 1)
    assert not rep.is_warning

    # Push over warning threshold (>= 80% of 15 is 12 requests)
    reporter.record_usage("alpha_default", input_tokens=0, output_tokens=0, requests=8)
    rep2 = reporter.get_report("alpha_default")
    assert rep2.requests_used == 13
    assert rep2.is_warning
    assert any("Requests per minute near ceiling" in w for w in rep2.warnings)

    # Optional alpha_gpt_oss preserves Groq limits (rpm 30)
    reporter.record_usage("alpha_gpt_oss", input_tokens=100, output_tokens=50, requests=25)
    rep_groq = reporter.get_report("alpha_gpt_oss")
    assert rep_groq.requests_per_minute_limit == 30
    assert rep_groq.is_warning

    # Optional alpha_gemini preserves Gemini limits (rpm 15)
    reporter.record_usage("alpha_gemini", input_tokens=100, output_tokens=50, requests=13)
    rep_gem = reporter.get_report("alpha_gemini")
    assert rep_gem.requests_per_minute_limit == 15
    assert rep_gem.is_warning


def test_quota_extraction_from_whiteboard_events() -> None:
    reporter = QuotaReporter()
    events = [
        {
            "event_type": "agent.llm_call",
            "data": {
                "agent_id": "alpha",
                "input_tokens": 120,
                "output_tokens": 80,
            },
        },
        {
            "event_type": "trace.span",
            "data": {
                "name": "adapter.invoke",
                "attributes": {
                    "alias": "beta_default",
                    "input_tokens": 200,
                    "output_tokens": 150,
                },
            },
        },
    ]

    reporter.extract_from_events(events)

    rep_alpha = reporter.get_report("alpha_default")
    assert rep_alpha.requests_used == 1
    assert rep_alpha.tokens_used == 200

    rep_beta = reporter.get_report("beta_default")
    assert rep_beta.requests_used == 1
    assert rep_beta.tokens_used == 350


# ── 5. Instrumentation Hooks ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_instrumented_router_and_whiteboard(tmp_path: Path) -> None:
    sink_file = tmp_path / "router_wb_traces.jsonl"
    set_trace_context(jsonl_path=sink_file)

    try:
        wb = InMemoryWhiteboardBackend()
        session_id = await wb.create_session(ttl_s=3600.0)
        transport = InProcessTransport()
        router = Router(whiteboard=wb, transport=transport)

        client = WhiteboardClient(wb, session_id=session_id, author="alpha")
        await client.put("key1", "val1")

        async def _beta_handler(req: Any) -> Any:
            return None

        transport.register_agent("beta", _beta_handler)

        msg = UACPMessage(
            correlation_id="corr-1",
            trace_id="tr-1",
            sender=Party(agent_id="alpha"),
            recipient=Party(agent_id="beta"),
            intent=Intent.heartbeat,
            payload={},
        )
        await router.send(msg, session_id=session_id)

        spans = load_spans_from_jsonl(sink_file)
        span_names = [s.name for s in spans]
        assert "whiteboard.write" in span_names
        assert "router.send" in span_names

        wb_span = next(s for s in spans if s.name == "whiteboard.write")
        assert wb_span.attributes.get("key") == "key1"
        assert wb_span.attributes.get("author") == "alpha"

        router_span = next(s for s in spans if s.name == "router.send")
        assert router_span.attributes.get("sender") == "alpha"
        assert router_span.attributes.get("recipient") == "beta"
        assert router_span.attributes.get("intent") == "heartbeat"
    finally:
        set_trace_context(jsonl_path=None)


# ── 6. CLI `uacp trace` Command ──────────────────────────────────────────────


def test_cli_trace_command(tmp_path: Path) -> None:
    runner = CliRunner()

    trace_file = tmp_path / "test_spans.jsonl"
    s1 = Span(trace_id="t1", span_id="sp1", name="root_process", status="ok", duration_ms=45.2)
    s2 = Span(
        trace_id="t1",
        span_id="sp2",
        parent_id="sp1",
        name="adapter.invoke",
        status="ok",
        duration_ms=12.5,
        attributes={"alias": "alpha_default", "input_tokens": 100, "output_tokens": 50},
    )
    with trace_file.open("w", encoding="utf-8") as f:
        f.write(s1.model_dump_json() + "\n")
        f.write(s2.model_dump_json() + "\n")

    res = runner.invoke(uacp_app, ["trace", "--jsonl", str(trace_file)])
    assert res.exit_code == 0
    assert "root_process" in res.output
    assert "adapter.invoke" in res.output
    assert "API Quota Utilization" in res.output


# ── 7. Frontend Helpers ──────────────────────────────────────────────────────


def test_frontend_helpers() -> None:
    s1 = Span(trace_id="t1", span_id="1", name="parent", status="ok", duration_ms=100.0)
    s2 = Span(
        trace_id="t1",
        span_id="2",
        parent_id="1",
        name="child",
        status="error",
        error="Boom",
        duration_ms=30.0,
    )

    tree = format_spans_for_tree([s1, s2])
    assert len(tree) == 1
    assert tree[0]["name"] == "parent"
    assert len(tree[0]["children"]) == 1
    assert tree[0]["children"][0]["name"] == "child"
    assert tree[0]["children"][0]["error"] == "Boom"

    summary = calculate_trace_summary([s1, s2])
    assert summary["total_spans"] == 2
    assert summary["ok_count"] == 1
    assert summary["error_count"] == 1
    assert summary["total_duration_ms"] == 130.0

    report = QuotaReport(
        alias="alpha_default",
        provider="gemini",
        requests_used=10,
        tokens_used=5000,
        requests_per_minute_limit=15,
        tokens_per_minute_limit=100000,
        rpm_percent=66.7,
        tpm_percent=5.0,
        daily_percent=0.6,
        is_warning=False,
    )
    progress_data = format_quota_progress([report])
    assert len(progress_data) == 1
    assert progress_data[0]["alias"] == "alpha_default"
    assert progress_data[0]["status_badge"] == "✅ Healthy"
