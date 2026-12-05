"""Single-agent monolithic baseline runner for benchmark comparison."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from examples.data.make_ledger import find_anomalies_baseline

from uacp.adapters.base import Adapter, ProviderError, RateLimited, TruncatedOutput
from uacp.adapters.enforcer import OutputViolation
from uacp.adapters.registry import get_adapter
from uacp.agents.alpha_research import Finding
from uacp.agents.base import Agent
from uacp.agents.beta_execution import FinalReport, VerificationDetails
from uacp.agents.sandbox import (
    SandboxOutputLimitError,
    SandboxResult,
    SandboxSecurityError,
    SandboxTimeoutError,
    run_in_sandbox,
    static_check,
)
from uacp.benchmark.metrics import (
    BenchmarkRunMetrics,
    build_run_metrics,
    resolve_strongest_alias,
    sanitize_error_reason,
)
from uacp.memory.whiteboard.client import WhiteboardClient
from uacp.memory.whiteboard.inmem_backend import InMemoryWhiteboardBackend
from uacp.runner.metrics import validate_final_report_schema
from uacp.runner.task_division_runner import (
    BenchmarkTrackingAdapter,
    CallBudgetTracker,
    MaxCallsExceededError,
    _RunWaitAccumulator,
    default_task_division_registry,
    track_sleep_waits,
)
from uacp.scl.context import RuntimeContext, bind
from uacp.scl.parser import parse_file
from uacp.scl.validate import validate_strict


def _resolve_single_agent_scl_path(scl_path: str | Path | None = None) -> Path:
    """Locate examples/single_agent.scl relative to cwd or repository root."""
    if scl_path is not None:
        return Path(scl_path)
    cwd_candidate = Path.cwd() / "examples" / "single_agent.scl"
    if cwd_candidate.is_file():
        return cwd_candidate
    current = Path(__file__).resolve().parent
    for _ in range(4):
        cand = current / "examples" / "single_agent.scl"
        if cand.is_file():
            return cand
        current = current.parent
    return cwd_candidate


def _extract_single_agent_output(
    parsed_result: Any,
) -> tuple[list[dict[str, Any]], str, str, list[str]]:
    """Extract (anomalies, python_code, rationale, risks) from single-agent SCL output."""
    anomalies: list[dict[str, Any]] = []
    code = ""
    rationale = ""
    risks: list[str] = []

    if isinstance(parsed_result, dict):
        raw_anomalies = parsed_result.get("anomalies") or []
        if isinstance(raw_anomalies, list):
            for item in raw_anomalies:
                anomalies.append(Finding.from_raw(item).model_dump())
        code = str(parsed_result.get("python_code") or "")
        rationale = str(parsed_result.get("rationale") or "")
        raw_risks = parsed_result.get("risks") or []
        if isinstance(raw_risks, list):
            risks = [str(r) for r in raw_risks]
        elif isinstance(raw_risks, str):
            risks = [raw_risks]
    elif isinstance(parsed_result, str):
        code_match = re.search(r"```python(.*?)```", parsed_result, re.DOTALL)
        code = code_match.group(1).strip() if code_match else parsed_result.strip()
        rationale = "Extracted from raw string output."

    return anomalies, code, rationale, risks


def _try_execute_in_sandbox(
    code: str,
    ledger: list[dict[str, Any]],
    *,
    timeout_s: float = 10.0,
) -> tuple[bool, SandboxResult | None, str | None]:
    """Run AST static check and subprocess sandbox execution."""
    try:
        static_check(code)
    except SandboxSecurityError as sec_err:
        return False, None, f"Static security check rejected code: {sec_err}"
    except Exception as exc:
        return False, None, f"Static check exception: {exc}"

    try:
        res = run_in_sandbox(code, ledger, timeout_s=timeout_s)
        if res.exit_code != 0:
            err_msg = res.error or f"Process exited with non-zero code {res.exit_code}"
            return False, res, f"Sandbox execution failed: {err_msg}"
        return True, res, None
    except SandboxTimeoutError as t_err:
        return False, None, f"Sandbox execution timed out: {t_err}"
    except SandboxOutputLimitError as o_err:
        return False, None, f"Sandbox output limit exceeded: {o_err}"
    except Exception as exc:
        return False, None, f"Sandbox error: {exc}"


def _is_context_limit_error(exc: Exception) -> bool:
    """Detect whether a provider error indicates exceeded context/input size."""
    if isinstance(exc, TruncatedOutput):
        msg = str(exc).lower()
        return any(
            kw in msg for kw in ("context", "prompt", "input", "too long", "token limit")
        )
    if isinstance(exc, ProviderError):
        msg = str(exc).lower()
        return any(
            kw in msg
            for kw in (
                "context length",
                "context_length",
                "maximum context",
                "token limit",
                "too large",
                "413",
                "exceeds",
            )
        )
    return False


def estimate_compiled_input_size(compiled_req: Any, chars_per_token: int = 4) -> tuple[int, int]:
    """Compute (input_chars, estimated_input_tokens) for a compiled prompt request."""
    total_chars = len(getattr(compiled_req, "system", None) or "")
    for msg in getattr(compiled_req, "messages", []):
        total_chars += len(getattr(msg, "content", "") or "")
    divisor = max(1, chars_per_token)
    est_tokens = max(1, (total_chars + divisor - 1) // divisor) if total_chars > 0 else 0
    return total_chars, est_tokens


async def run_single_agent_benchmark(
    task_description: str,
    ledger: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    *,
    size: str = "custom",
    repeat: int = 1,
    seed: int = 42,
    single_alias: str | None = None,
    alpha_alias: str = "alpha_default",
    beta_alias: str = "beta_default",
    adapter_override: Adapter | None = None,
    scl_path: str | Path | None = None,
    sandbox_timeout_s: float = 10.0,
    chars_per_token: int = 4,
    max_input_chars: int | None = None,
    budget: CallBudgetTracker | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> BenchmarkRunMetrics:
    """Run the full task and whole ledger on one single agent with strict output and sandbox."""
    registry, agent_aliases = default_task_division_registry(
        alpha_alias=alpha_alias,
        beta_alias=beta_alias,
    )
    strong_alias = resolve_strongest_alias(registry, agent_aliases)
    resolved_alias = single_alias or strong_alias

    raw_adapter = adapter_override or get_adapter(resolved_alias)
    wait_acc = _RunWaitAccumulator()
    tracked_adapter = BenchmarkTrackingAdapter(
        raw_adapter,
        alias=resolved_alias,
        agent_id="single_agent",
        budget=budget,
        wait_acc=wait_acc,
        clock=clock,
    )

    resolved_scl = _resolve_single_agent_scl_path(scl_path)
    doc = parse_file(str(resolved_scl))
    validate_strict(doc)

    runtime_payload: dict[str, Any] = {
        "task": task_description,
        "ledger_v1": ledger,
    }
    bound_data = {
        **runtime_payload,
        "data": dict(runtime_payload),
        "runtime": {"payload": dict(runtime_payload)},
    }
    bound_doc = bind(doc, RuntimeContext(bound_data))
    compiled_req = tracked_adapter.compile(bound_doc, task_description)
    input_chars, est_tokens = estimate_compiled_input_size(
        compiled_req, chars_per_token=chars_per_token
    )

    t0 = clock()
    max_ctx = tracked_adapter.capabilities.max_context
    if est_tokens > max_ctx or (max_input_chars is not None and input_chars > max_input_chars):
        wall_time = max(0.0, clock() - t0)
        return build_run_metrics(
            size=size,
            repeat=repeat,
            seed=seed,
            system="single_agent",
            wall_time_s=wall_time,
            waited_s=0.0,
            calls=[],
            strong_model_alias=strong_alias,
            repairs=0,
            schema_ok=False,
            findings=[],
            ground_truth=ground_truth,
            initial_ledger=ledger,
            corrected_ledger=None,
            error_reason="context_limit",
        )

    backend = InMemoryWhiteboardBackend()
    session_id = await backend.create_session(ttl_s=3600.0)
    wb_client = WhiteboardClient(backend, session_id=session_id, author="single_agent")
    agent = Agent(
        agent_id="single_agent",
        scl_path=resolved_scl,
        adapter=tracked_adapter,
        whiteboard=wb_client,
    )

    findings: list[dict[str, Any]] = []
    corrected_ledger: list[dict[str, Any]] | None = None
    schema_ok = False
    error_reason: str | None = None
    code_repairs = 0
    schema_repairs_on_failure = 0

    try:
        async with track_sleep_waits([raw_adapter], clock, wait_acc):
            tracked_adapter.current_intent = "single_agent_audit_and_mitigate"
            parsed_out, _usage = await agent.run_llm(
                user_message=task_description,
                runtime_data=runtime_payload,
                session_id=session_id,
                intent="single_agent_audit_and_mitigate",
            )
            findings, code, rationale, risks = _extract_single_agent_output(parsed_out)

            exec_ok, sandbox_res, exec_error = _try_execute_in_sandbox(
                code, ledger, timeout_s=sandbox_timeout_s
            )

            # Same 1-repair limit on code validation/sandbox execution as Agent Beta
            if not exec_ok:
                code_repairs = 1
                repair_prompt = (
                    f"The generated remediation code failed validation/execution:\n"
                    f"{exec_error}\n\n"
                    f"Please repair the code. The output must strictly define "
                    f"`def mitigate(ledger: list[dict]) -> tuple[list[dict], list[dict]]`, "
                    f"use ONLY allowlisted standard modules, "
                    f"avoid calls to prohibited functions (eval, exec, open, compile), "
                    f"avoid dunder attributes, and fix all anomalies."
                )
                tracked_adapter.current_intent = "single_agent_remediation_repair"
                repair_out, _repair_usage = await agent.run_llm(
                    user_message=repair_prompt,
                    runtime_data=runtime_payload,
                    session_id=session_id,
                    intent="single_agent_remediation_repair",
                )
                rep_findings, rep_code, rep_rationale, rep_risks = _extract_single_agent_output(
                    repair_out
                )
                if rep_findings and not findings:
                    findings = rep_findings
                if rep_code:
                    code = rep_code
                    rationale = rep_rationale or rationale
                    risks = rep_risks or risks
                exec_ok, sandbox_res, exec_error = _try_execute_in_sandbox(
                    code, ledger, timeout_s=sandbox_timeout_s
                )

            code_sha256 = hashlib.sha256(code.encode("utf-8")).hexdigest() if code else ""
            if exec_ok and sandbox_res is not None and sandbox_res.exit_code == 0:
                corrected_ledger = sandbox_res.corrected_ledger
                remaining = find_anomalies_baseline(corrected_ledger)
                mitigated = max(0, len(findings) - len(remaining))
                verif_passed = len(remaining) == 0
                final_report = FinalReport(
                    session_id=session_id,
                    anomalies_found=len(findings),
                    anomalies_mitigated=mitigated,
                    code_sha256=code_sha256,
                    verification=VerificationDetails(
                        passed=verif_passed,
                        details=(
                            "Verification passed: 0 baseline anomalies remaining."
                            if verif_passed
                            else f"Verification incomplete: {len(remaining)} anomalies remain."
                        ),
                    ),
                    residual_risks=risks,
                    metadata={
                        "repairs_attempted": code_repairs,
                        "rationale": rationale,
                    },
                )
            else:
                final_report = FinalReport(
                    session_id=session_id,
                    anomalies_found=len(findings),
                    anomalies_mitigated=0,
                    code_sha256=code_sha256,
                    verification=VerificationDetails(
                        passed=False,
                        details=f"Remediation code failed execution: {exec_error}",
                    ),
                    residual_risks=risks or ["Remediation execution failed."],
                    metadata={
                        "repairs_attempted": code_repairs,
                        "error": exec_error,
                    },
                )
                error_reason = f"sandbox_failed: {exec_error}"

            await wb_client.write_model("final_report.v1", final_report)
            schema_ok, _ = validate_final_report_schema(final_report.model_dump())

    except MaxCallsExceededError:
        error_reason = "max_calls_exceeded"
        schema_ok = False
    except OutputViolation as exc:
        schema_repairs_on_failure = max(0, len(tracked_adapter.calls) - 1)
        error_reason = f"schema_violation: {exc}"
        schema_ok = False
    except RateLimited:
        error_reason = "rate_limited"
        schema_ok = False
    except Exception as exc:
        if budget is not None and budget.limit_reached:
            error_reason = "max_calls_exceeded"
        elif _is_context_limit_error(exc):
            error_reason = "context_limit"
        else:
            error_reason = sanitize_error_reason(f"{type(exc).__name__}: {exc}")
        schema_ok = False

    wall_time = max(0.0, clock() - t0)
    events = await backend.events(session_id)
    schema_repairs = sum(
        int(ev.data.get("repairs", 0))
        for ev in events
        if ev.event_type == "agent.llm_call" and isinstance(ev.data, dict)
    )
    if schema_repairs == 0 and schema_repairs_on_failure > 0:
        schema_repairs = schema_repairs_on_failure

    return build_run_metrics(
        size=size,
        repeat=repeat,
        seed=seed,
        system="single_agent",
        wall_time_s=wall_time,
        waited_s=wait_acc.waited_s,
        calls=tracked_adapter.calls,
        strong_model_alias=strong_alias,
        repairs=schema_repairs + code_repairs,
        schema_ok=schema_ok,
        findings=findings,
        ground_truth=ground_truth,
        initial_ledger=ledger,
        corrected_ledger=corrected_ledger,
        hops=None,
        subtask_count=None,
        error_reason=error_reason,
    )
