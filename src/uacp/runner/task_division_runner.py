"""Multi-agent task division execution runner and single-agent baseline benchmark."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import time
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console

from uacp.adapters.base import (
    Adapter,
    AdapterCapabilities,
    CompiledRequest,
    LLMResult,
    Message,
    RateLimited,
    Usage,
)
from uacp.adapters.fake_adapter import FakeAdapter
from uacp.adapters.registry import get_adapter
from uacp.agents.alpha_research import AlphaResearchAgent
from uacp.agents.base import Agent
from uacp.agents.beta_execution import BetaExecutionAgent
from uacp.agents.task_division import (
    ComplexityNegotiationPolicy,
    DivisionSummary,
    SubtaskAssignment,
    SubtaskResult,
    TaskDivisionCoordinator,
    TaskPlan,
)
from uacp.memory.whiteboard.base import WhiteboardBackend
from uacp.memory.whiteboard.client import WhiteboardClient
from uacp.memory.whiteboard.inmem_backend import InMemoryWhiteboardBackend
from uacp.memory.whiteboard.sqlite_backend import SqliteWhiteboardBackend
from uacp.protocol.capabilities import AgentCard, Capability, CapabilityRegistry
from uacp.protocol.circuit_breaker import CircuitBreaker
from uacp.protocol.messages import Intent, Party, TaskDelegationPayload, UACPMessage
from uacp.protocol.transport.inproc import InProcessTransport
from uacp.runner.trace import RunnerTracer, TracingRouter, TracingWhiteboardBackend
from uacp.scl.context import BoundDocument


class SingleAgentBaselineResult(BaseModel):
    """Execution metrics from executing the entire complex task through a single agent."""

    model_config = ConfigDict(extra="ignore")

    task: str
    output: str
    wall_time_seconds: float
    total_tokens: int
    input_tokens: int
    output_tokens: int
    repairs: int
    passed_schema: bool
    confidence: float = 1.0


async def run_single_agent_baseline(
    task: str,
    adapter: Adapter,
    scl_path: str | Path = "examples/task_worker.scl",
    whiteboard_backend: WhiteboardBackend | None = None,
    session_id: str | None = None,
) -> SingleAgentBaselineResult:
    """Run complex task through a single monolithic agent without decomposition or delegation.

    Provides a clean benchmark baseline to evaluate multi-agent performance,
    token utilization, and error recovery in Step 24.
    """
    backend = whiteboard_backend or InMemoryWhiteboardBackend()
    sid = session_id or await backend.create_session(ttl_s=3600.0)
    wb_client = WhiteboardClient(backend, session_id=sid, author="baseline_agent")

    agent = Agent(
        agent_id="baseline_agent",
        scl_path=scl_path,
        adapter=adapter,
        whiteboard=wb_client,
    )

    t0 = time.perf_counter()
    passed = True
    repairs = 0
    confidence = 1.0

    try:
        raw_output, usage = await agent.run_llm(
            user_message=task,
            runtime_data={
                "subtask": {
                    "id": "single-agent-monolith",
                    "title": "Monolithic Task Execution",
                    "description": task,
                },
                "dependency_outputs": {},
            },
            session_id=sid,
            intent="monolithic_baseline",
        )
        if isinstance(raw_output, dict):
            out_text = str(raw_output.get("output", raw_output))
            confidence = float(raw_output.get("confidence", 1.0))
        else:
            out_text = str(raw_output)
    except Exception as exc:
        passed = False
        out_text = f"Baseline execution error: {exc}"
        usage = Usage(requests=1, input_tokens=0, output_tokens=0)

    duration = time.perf_counter() - t0
    in_tok = getattr(usage, "input_tokens", 0)
    out_tok = getattr(usage, "output_tokens", 0)

    return SingleAgentBaselineResult(
        task=task,
        output=out_text,
        wall_time_seconds=round(duration, 3),
        total_tokens=in_tok + out_tok,
        input_tokens=in_tok,
        output_tokens=out_tok,
        repairs=repairs,
        passed_schema=passed,
        confidence=confidence,
    )


# ── Default Offline Scripted Fixtures ───────────────────────────────────────

DEFAULT_DECOMPOSITION_OUTPUT: dict[str, Any] = {
    "task_summary": "Comprehensive Financial Fraud Audit and Automated Remediation Pipeline",
    "subtasks": [
        {
            "id": "subtask-1",
            "title": "Ledger Invariant & Anomaly Analysis",
            "description": "Analyze transactions for rounding drift, sign flips, and duplicates.",
            "complexity_score": 8,
            "complexity_tier": "high",
            "required_capability": "financial_audit",
            "estimated_tokens": 1500,
            "depends_on": [],
            "proposed_assignee": "alpha",
        },
        {
            "id": "subtask-2",
            "title": "Automated Remediation Code Generation",
            "description": "Synthesize Python code to fix identified ledger discrepancies.",
            "complexity_score": 4,
            "complexity_tier": "low",
            "required_capability": "remediation_execution",
            "estimated_tokens": 900,
            "depends_on": ["subtask-1"],
            "proposed_assignee": "beta",
        },
        {
            "id": "subtask-3",
            "title": "Final Compliance Attestation & Verification",
            "description": "Cross-check corrected transactions and verify balance integrity.",
            "complexity_score": 7,
            "complexity_tier": "high",
            "required_capability": "financial_audit",
            "estimated_tokens": 1100,
            "depends_on": ["subtask-2"],
            "proposed_assignee": "alpha",
        },
    ],
}

DEFAULT_ALPHA_WORKER_OUTPUT_1: dict[str, Any] = {
    "subtask_id": "subtask-1",
    "status": "completed",
    "output": "Audit found 3 anomalies: duplicate TX-105, rounding drift, and imbalance.",
    "confidence": 0.98,
    "notes": "Verified 250 ledger entries against double-entry invariant.",
}

DEFAULT_BETA_WORKER_OUTPUT: dict[str, Any] = {
    "subtask_id": "subtask-2",
    "status": "completed",
    "output": "Synthesized remediation patch 'mitigator.py' removing TX-105 and adjusting TX-108.",
    "confidence": 0.95,
    "notes": "Static checks and sandbox validation succeeded.",
}

DEFAULT_ALPHA_WORKER_OUTPUT_2: dict[str, Any] = {
    "subtask_id": "subtask-3",
    "status": "completed",
    "output": "Attestation passed: Final ledger balanced to $0.00 drift across all accounts.",
    "confidence": 1.0,
    "notes": "Compliance sign-off approved.",
}


async def run_task_division_pipeline(
    task_description: str,
    alpha_alias: str = "alpha_default",
    beta_alias: str = "beta_default",
    backend_type: str = "inmem",
    db_path: str = "uacp_whiteboard.db",
    offline: bool = False,
    replay_file: str | Path | None = None,
    record_file: str | Path | None = None,
    yes: bool = False,
    max_hops: int = 10,
    console: Console | None = None,
) -> tuple[int, DivisionSummary | None, TaskPlan | None]:
    """Execute the multi-agent task planning, negotiation, and division workflow.

    Returns:
        Tuple of (exit_code, summary, plan).
    """
    c = console or Console()
    tracer = RunnerTracer(console=c)
    tracer.print_section("UACP Complexity-Based Task Planning & Division")
    tracer.on_info(f"Task: {task_description}")

    # 1. Setup Whiteboard
    raw_wb: WhiteboardBackend
    if backend_type.strip().lower() == "sqlite":
        raw_wb = SqliteWhiteboardBackend(db_path)
    else:
        raw_wb = InMemoryWhiteboardBackend()

    session_id = await raw_wb.create_session(ttl_s=3600.0, max_hops=max_hops)
    whiteboard = TracingWhiteboardBackend(raw_wb, tracer=tracer)
    client = WhiteboardClient(whiteboard, session_id=session_id, author="coordinator")

    # 2. Setup Transport and Router
    transport = InProcessTransport()
    registry = CapabilityRegistry()
    breaker = CircuitBreaker(whiteboard=whiteboard, max_hops=max_hops)
    router = TracingRouter(
        tracer=tracer,
        whiteboard=whiteboard,
        transport=transport,
        registry=registry,
        circuit_breaker=breaker,
        max_hops=max_hops,
    )

    # 3. Setup Adapters (offline or live)
    alpha_adapter: Adapter
    beta_adapter: Adapter

    if offline:
        tracer.on_info("Running in --offline mode with deterministic FakeAdapters.")
        alpha_adapter = FakeAdapter(
            script=[
                DEFAULT_DECOMPOSITION_OUTPUT,
                DEFAULT_ALPHA_WORKER_OUTPUT_1,
                DEFAULT_ALPHA_WORKER_OUTPUT_2,
            ]
        )
        beta_adapter = FakeAdapter(script=[DEFAULT_BETA_WORKER_OUTPUT])
    else:
        alpha_adapter = get_adapter(alpha_alias)
        beta_adapter = get_adapter(beta_alias)

    # 4. Construct Agents
    cap_audit = Capability(
        name="financial_audit",
        description="Deep forensic audit and anomaly inspection",
        complexity_level=5,
        strengths=["audit", "analysis", "reasoning"],
    )
    cap_remediation = Capability(
        name="remediation_execution",
        description="Fast code synthesis and execution",
        complexity_level=3,
        strengths=["code_generation", "execution"],
    )

    card_alpha = AgentCard(
        agent_id="alpha",
        engine="gemini",
        role="Deep Reasoning & Task Analyst",
        capabilities=[cap_audit],
    )
    card_beta = AgentCard(
        agent_id="beta",
        engine="groq",
        role="Fast Execution Specialist",
        capabilities=[cap_remediation],
    )

    agent_alpha = Agent(
        agent_id="alpha",
        adapter=alpha_adapter,
        whiteboard=WhiteboardClient(whiteboard, session_id=session_id, author="alpha"),
        router=router,
        card=card_alpha,
        capabilities=[cap_audit],
        negotiation_policy=ComplexityNegotiationPolicy(high_complexity_threshold=7),
    )
    agent_beta = Agent(
        agent_id="beta",
        adapter=beta_adapter,
        whiteboard=WhiteboardClient(whiteboard, session_id=session_id, author="beta"),
        router=router,
        card=card_beta,
        capabilities=[cap_remediation],
        negotiation_policy=ComplexityNegotiationPolicy(high_complexity_threshold=7),
    )

    # Register with transport
    async def _alpha_handler(req: Any) -> Any:
        return None

    async def _beta_handler(req: Any) -> Any:
        return None

    transport.register_agent("alpha", _alpha_handler)
    transport.register_agent("beta", _beta_handler)

    workers = {"alpha": agent_alpha, "beta": agent_beta}
    coordinator = TaskDivisionCoordinator(
        planner_agent=agent_alpha,
        worker_agents=workers,
        router=router,
        whiteboard=client,
    )

    # 5. Execute Pipeline
    try:
        t0 = time.perf_counter()
        plan = await coordinator.decompose_task(task_description)
        tracer.on_info(f"Decomposed task into {len(plan.subtasks)} subtasks forming a valid DAG.")

        assignments = await coordinator.negotiate_assignments(plan)
        for a in assignments:
            info_str = f"score={a.complexity_score}, tier={a.complexity_tier}"
            tracer.on_info(f"Assigned '{a.subtask_id}' -> '{a.assigned_to}' ({info_str})")

        results = await coordinator.execute_plan(plan, assignments)
        for r in results:
            tracer.on_info(f"Subtask '{r.subtask_id}' by '{r.executor}': status={r.status}")

        wall_time = time.perf_counter() - t0
        summary = await coordinator.merge_and_summarize(plan, assignments, results, wall_time)

        tracer.on_info("Multi-agent task division pipeline completed successfully.")
        return 0, summary, plan

    except Exception as exc:
        tracer.console.print(f"[bold red]Task division failed: {exc}[/bold red]")
        return 1, None, None


# ── Benchmark Hook: Structured Task-Division Runner & Per-Call Tracking ──────


class MaxCallsExceededError(RuntimeError):
    """Raised when a benchmark run reaches its configured --max-calls ceiling."""


class LLMCallUsage(BaseModel):
    """Per-call LLM invocation usage and latency record."""

    model_config = ConfigDict(frozen=True)

    agent_id: str
    alias: str
    provider: str
    model_id: str
    intent: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    duration_s: float = 0.0
    waited_s: float = 0.0
    error: str | None = None


class CallBudgetTracker:
    """Thread/task-local call budget and wait-time accumulator across benchmark calls."""

    def __init__(self, max_calls: int | None = None) -> None:
        self.max_calls = max_calls
        self.calls_made = 0
        self.limit_reached = False

    def check_before_call(self) -> None:
        """Raise MaxCallsExceededError if another call would exceed max_calls."""
        if self.max_calls is not None and self.calls_made >= self.max_calls:
            self.limit_reached = True
            raise MaxCallsExceededError(
                f"Reached maximum LLM call budget ({self.max_calls})."
            )

    def record_call(self) -> None:
        """Increment cumulative calls made."""
        self.calls_made += 1


class _RunWaitAccumulator:
    """Per-run wait accumulator shared between sleep tracker and adapter wrapper."""

    def __init__(self) -> None:
        self.waited_s = 0.0


_SLEEP_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar(
    "uacp_benchmark_sleep_depth", default=0
)


def _find_quota_guard(adapter: Adapter) -> Any | None:
    """Walk .inner wrapper chain to find an attached QuotaGuard instance, if any."""
    curr: Any = adapter
    visited: set[int] = set()
    while curr is not None and id(curr) not in visited:
        visited.add(id(curr))
        qg = getattr(curr, "quota_guard", None)
        if qg is not None and hasattr(qg, "sleep"):
            return qg
        curr = getattr(curr, "inner", None)
    return None


@contextlib.asynccontextmanager
async def track_sleep_waits(
    adapters: list[Adapter],
    clock: Callable[[], float],
    wait_acc: _RunWaitAccumulator,
) -> AsyncIterator[None]:
    """Measure time spent sleeping in QuotaGuard and backoff retries without double-counting."""
    orig_asyncio_sleep: Callable[[float], Any] = asyncio.sleep
    patched_guards: list[tuple[Any, Any]] = []

    def _make_sleep_wrapper(orig_fn: Callable[[float], Any]) -> Callable[[float], Any]:
        async def _wrapped_sleep(delay: float) -> Any:
            depth = _SLEEP_DEPTH.get()
            token = _SLEEP_DEPTH.set(depth + 1)
            t0 = clock()
            try:
                return await orig_fn(delay)
            finally:
                elapsed = max(0.0, clock() - t0)
                if depth == 0:
                    wait_acc.waited_s += elapsed
                _SLEEP_DEPTH.reset(token)

        return _wrapped_sleep

    for ad in adapters:
        qg = _find_quota_guard(ad)
        if qg is not None and not any(g is qg for g, _ in patched_guards):
            orig_qg_sleep = qg.sleep
            patched_guards.append((qg, orig_qg_sleep))
            qg.sleep = _make_sleep_wrapper(orig_qg_sleep)

    asyncio.sleep = _make_sleep_wrapper(orig_asyncio_sleep)  # type: ignore[assignment]
    try:
        yield
    finally:
        asyncio.sleep = orig_asyncio_sleep  # type: ignore[assignment]
        for qg, orig_qg_sleep in patched_guards:
            qg.sleep = orig_qg_sleep


class BenchmarkTrackingAdapter(Adapter):
    """Adapter wrapper recording per-call usage, waits, and enforcing --max-calls."""

    def __init__(
        self,
        inner: Adapter,
        *,
        alias: str,
        agent_id: str,
        model_id: str = "",
        budget: CallBudgetTracker | None = None,
        wait_acc: _RunWaitAccumulator | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.inner = inner
        self.alias = alias
        self.agent_id = agent_id
        self.model_id = model_id or getattr(inner, "model_id", "")
        self.budget = budget
        self.wait_acc = wait_acc
        self.clock = clock
        self.calls: list[LLMCallUsage] = []
        self.current_intent: str = ""

    @property
    def name(self) -> str:  # type: ignore[override]
        return self.inner.name

    @property
    def capabilities(self) -> AdapterCapabilities:  # type: ignore[override]
        return self.inner.capabilities

    @property
    def quota_guard(self) -> Any:
        return getattr(self.inner, "quota_guard", None)

    def compile(self, bound_doc: BoundDocument, user_message: str | Message) -> CompiledRequest:
        return self.inner.compile(bound_doc, user_message)

    async def invoke(self, request: CompiledRequest) -> LLMResult:
        if self.budget is not None:
            self.budget.check_before_call()

        if hasattr(request, "messages") and isinstance(request.messages, list):
            raw_msgs: list[Any] = list(request.messages)
            request.messages = [
                Message(role=m["role"], content=m["content"])
                if isinstance(m, dict) and "role" in m and "content" in m
                else m
                for m in raw_msgs
            ]

        if self.budget is not None:
            self.budget.record_call()

        t0 = self.clock()
        waited_before = self.wait_acc.waited_s if self.wait_acc is not None else 0.0
        err_msg: str | None = None
        result: LLMResult | None = None
        try:
            result = await self.inner.invoke(request)
            return result
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            duration = max(0.0, self.clock() - t0)
            waited_after = self.wait_acc.waited_s if self.wait_acc is not None else waited_before
            call_waited = max(0.0, waited_after - waited_before)
            in_tok = result.usage.input_tokens if result is not None and result.usage else 0
            out_tok = result.usage.output_tokens if result is not None and result.usage else 0
            self.calls.append(
                LLMCallUsage(
                    agent_id=self.agent_id,
                    alias=self.alias,
                    provider=self.inner.name,
                    model_id=request.model or self.model_id,
                    intent=self.current_intent,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=in_tok + out_tok,
                    duration_s=round(duration, 6),
                    waited_s=round(call_waited, 6),
                    error=err_msg,
                )
            )


class TaskDivisionRunResult(BaseModel):
    """Structured result from running the task-division pipeline on a ledger."""

    model_config = ConfigDict(extra="ignore")

    exit_code: int
    summary: DivisionSummary | None = None
    plan: TaskPlan | None = None
    assignments: list[SubtaskAssignment] = Field(default_factory=list)
    subtask_results: list[SubtaskResult] = Field(default_factory=list)
    calls: list[LLMCallUsage] = Field(default_factory=list)
    findings: list[dict[str, Any]] = Field(default_factory=list)
    final_report: dict[str, Any] | None = None
    repairs: int = 0
    hops: int = 0
    subtask_count: int = 0
    wall_time_s: float = 0.0
    waited_s: float = 0.0
    error_reason: str | None = None


def _resolve_repo_path(rel_path: str) -> Path:
    """Resolve a path relative to cwd or repository root."""
    candidate = Path.cwd() / rel_path
    if candidate.exists():
        return candidate
    current = Path(__file__).resolve().parent
    for _ in range(4):
        cand = current / rel_path
        if cand.exists():
            return cand
        current = current.parent
    return candidate


def default_task_division_registry(
    alpha_engine: str = "gemini",
    beta_engine: str = "groq",
    alpha_alias: str = "alpha_default",
    beta_alias: str = "beta_default",
) -> tuple[CapabilityRegistry, dict[str, str]]:
    """Build the default task-division CapabilityRegistry and agent_id -> alias map."""
    registry = CapabilityRegistry()
    cap_audit = Capability(
        name="financial_audit",
        description="Deep forensic audit and anomaly inspection",
        complexity_level=5,
        strengths=["audit", "analysis", "reasoning"],
    )
    cap_remediation = Capability(
        name="remediation_execution",
        description="Fast code synthesis and execution",
        complexity_level=3,
        strengths=["code_generation", "execution"],
    )
    registry.register(
        AgentCard(
            agent_id="alpha",
            engine=alpha_engine,
            role="Deep Reasoning & Forensic Financial Auditor",
            capabilities=[cap_audit],
        )
    )
    registry.register(
        AgentCard(
            agent_id="beta",
            engine=beta_engine,
            role="Fast Remediation Engineer & Sandbox Executor",
            capabilities=[cap_remediation],
        )
    )
    return registry, {"alpha": alpha_alias, "beta": beta_alias}


async def run_task_division_for_benchmark(
    task_description: str,
    ledger: list[dict[str, Any]],
    *,
    alpha_alias: str = "alpha_default",
    beta_alias: str = "beta_default",
    planner_alias: str | None = None,
    alpha_adapter_override: Adapter | None = None,
    beta_adapter_override: Adapter | None = None,
    planner_adapter_override: Adapter | None = None,
    entries_per_batch: int = 20,
    max_llm_calls: int = 10,
    max_hops: int = 10,
    sandbox_timeout_s: float = 10.0,
    budget: CallBudgetTracker | None = None,
    clock: Callable[[], float] = time.perf_counter,
    console: Console | None = None,
) -> TaskDivisionRunResult:
    """Execute planner -> negotiation -> Alpha -> Beta -> merge with per-call usage tracking."""
    quiet_console = console or Console(quiet=True)
    tracer = RunnerTracer(console=quiet_console)

    resolved_planner = planner_alias or beta_alias
    alpha_raw = alpha_adapter_override or get_adapter(alpha_alias)
    beta_raw = beta_adapter_override or get_adapter(beta_alias)
    if planner_adapter_override is not None:
        planner_raw = planner_adapter_override
    elif resolved_planner == beta_alias:
        planner_raw = beta_raw
    elif resolved_planner == alpha_alias:
        planner_raw = alpha_raw
    else:
        planner_raw = get_adapter(resolved_planner)

    wait_acc = _RunWaitAccumulator()
    planner_tracked = BenchmarkTrackingAdapter(
        planner_raw,
        alias=resolved_planner,
        agent_id="planner",
        budget=budget,
        wait_acc=wait_acc,
        clock=clock,
    )
    alpha_tracked = BenchmarkTrackingAdapter(
        alpha_raw,
        alias=alpha_alias,
        agent_id="alpha",
        budget=budget,
        wait_acc=wait_acc,
        clock=clock,
    )
    beta_tracked = BenchmarkTrackingAdapter(
        beta_raw,
        alias=beta_alias,
        agent_id="beta",
        budget=budget,
        wait_acc=wait_acc,
        clock=clock,
    )

    raw_wb = InMemoryWhiteboardBackend()
    session_id = await raw_wb.create_session(ttl_s=3600.0, max_hops=max_hops)
    whiteboard = TracingWhiteboardBackend(raw_wb, tracer=tracer)
    coord_client = WhiteboardClient(whiteboard, session_id=session_id, author="coordinator")
    await coord_client.put("ledger.v1", ledger)
    await coord_client.put("ledger", ledger)

    transport = InProcessTransport()
    registry, _ = default_task_division_registry(
        alpha_engine=alpha_raw.name,
        beta_engine=beta_raw.name,
        alpha_alias=alpha_alias,
        beta_alias=beta_alias,
    )
    circuit_breaker = CircuitBreaker(whiteboard=whiteboard, max_hops=max_hops)
    router = TracingRouter(
        tracer=tracer,
        whiteboard=whiteboard,
        transport=transport,
        registry=registry,
        circuit_breaker=circuit_breaker,
        max_hops=max_hops,
    )

    cap_audit = registry.get("alpha").capabilities[0]  # type: ignore[union-attr]
    cap_remediation = registry.get("beta").capabilities[0]  # type: ignore[union-attr]

    wb_planner = WhiteboardClient(whiteboard, session_id=session_id, author="planner")
    wb_alpha = WhiteboardClient(whiteboard, session_id=session_id, author="alpha")
    wb_beta = WhiteboardClient(whiteboard, session_id=session_id, author="beta")

    planner_agent = Agent(
        agent_id="planner",
        scl_path=_resolve_repo_path("examples/task_planner.scl"),
        adapter=planner_tracked,
        whiteboard=wb_planner,
        router=router,
    )
    alpha_agent = AlphaResearchAgent(
        agent_id="alpha",
        scl_path=_resolve_repo_path("examples/financial_auditor.scl"),
        adapter=alpha_tracked,
        alias=alpha_alias,
        whiteboard=wb_alpha,
        router=router,
        card=registry.get("alpha"),
        capabilities=[cap_audit],
        entries_per_batch=entries_per_batch,
        max_llm_calls=max_llm_calls,
        negotiation_policy=ComplexityNegotiationPolicy(high_complexity_threshold=7),
    )
    beta_agent = BetaExecutionAgent(
        agent_id="beta",
        scl_path=_resolve_repo_path("examples/beta_mitigator.scl"),
        adapter=beta_tracked,
        alias=beta_alias,
        whiteboard=wb_beta,
        router=router,
        card=registry.get("beta"),
        capabilities=[cap_remediation],
        timeout_s=sandbox_timeout_s,
        negotiation_policy=ComplexityNegotiationPolicy(high_complexity_threshold=7),
    )

    async def _alpha_transport_handler(req: Any) -> Any:
        msg = req.params if hasattr(req, "params") else req
        if getattr(msg, "intent", None) == Intent.negotiate:
            return await alpha_agent.handle(msg)
        return {"status": "acknowledged"}

    transport.register_agent("alpha", _alpha_transport_handler)
    beta_agent.register(registry, router)

    coordinator = TaskDivisionCoordinator(
        planner_agent=planner_agent,
        worker_agents={"alpha": alpha_agent, "beta": beta_agent},
        router=router,
        whiteboard=coord_client,
        planner_scl_path=_resolve_repo_path("examples/task_planner.scl"),
        worker_scl_path=_resolve_repo_path("examples/task_worker.scl"),
    )

    plan: TaskPlan | None = None
    assignments: list[SubtaskAssignment] = []
    subtask_results: list[SubtaskResult] = []
    summary: DivisionSummary | None = None
    error_reason: str | None = None

    tracked_sleep_adapters: list[Adapter] = [alpha_raw, beta_raw]
    if planner_raw is not alpha_raw and planner_raw is not beta_raw:
        tracked_sleep_adapters.append(planner_raw)

    t0 = clock()
    try:
        async with track_sleep_waits(tracked_sleep_adapters, clock, wait_acc):
            planner_tracked.current_intent = "task_planning"
            plan = await coordinator.decompose_task(task_description)
            assignments = await coordinator.negotiate_assignments(plan)
            assignment_map = {a.subtask_id: a.assigned_to for a in assignments}
            ordered_subtasks = plan.get_topological_order()
            audit_done = False

            for subtask in ordered_subtasks:
                executor_id = assignment_map.get(subtask.id, subtask.proposed_assignee)
                executor = coordinator.workers.get(executor_id, coordinator.planner)

                dep_outputs: dict[str, Any] = {}
                for dep_id in subtask.depends_on:
                    with contextlib.suppress(KeyError):
                        val = await coord_client.get(f"subtask_result.{dep_id}")
                        if isinstance(val, dict):
                            dep_outputs[dep_id] = val.get("output", "")
                        elif val is not None:
                            dep_outputs[dep_id] = str(val)

                is_audit = not audit_done and (
                    executor_id == "alpha" or subtask.required_capability == "financial_audit"
                )
                is_remediation = not is_audit and (
                    executor_id == "beta"
                    or subtask.required_capability
                    in ("remediation_execution", "ledger_remediation")
                )

                del_payload = TaskDelegationPayload(
                    instruction=subtask.description,
                    whiteboard_session_ref=session_id,
                ).model_dump()
                del_payload.update(
                    {
                        "task_id": subtask.id,
                        "task_description": subtask.description,
                        "dependency_outputs": dep_outputs,
                    }
                )
                if is_remediation:
                    del_payload["findings_key"] = "findings.v1"

                del_msg = UACPMessage(
                    correlation_id=f"bench-{uuid.uuid4().hex[:8]}",
                    trace_id=f"exec-{subtask.id}",
                    sender=Party(agent_id=coordinator.planner.agent_id),
                    recipient=Party(agent_id=executor_id),
                    intent=Intent.task_delegation,
                    payload=del_payload,
                )

                sub_t0 = clock()
                if is_remediation:
                    beta_tracked.current_intent = "ledger_remediation"
                elif is_audit:
                    alpha_tracked.current_intent = "financial_audit"
                else:
                    if executor_id == "alpha":
                        alpha_tracked.current_intent = f"exec_{subtask.id}"
                    else:
                        beta_tracked.current_intent = f"exec_{subtask.id}"

                resp = await router.send(
                    del_msg,
                    recipient_agent_id=executor_id,
                    session_id=session_id,
                )
                if budget is not None and budget.limit_reached:
                    raise MaxCallsExceededError(
                        f"Reached maximum LLM call budget ({budget.max_calls})."
                    )
                if resp.error is not None:
                    raise RuntimeError(f"Router error ({resp.error.code}): {resp.error.message}")

                if is_audit:
                    audit_done = True
                    report, _usage, _repairs = await alpha_agent.audit_ledger(
                        ledger=ledger,
                        instruction=subtask.description,
                        session_id=session_id,
                        entries_per_batch=entries_per_batch,
                        max_llm_calls=max_llm_calls,
                    )
                    await wb_alpha.write_model("findings.v1", report)
                    res = SubtaskResult(
                        subtask_id=subtask.id,
                        executor=executor_id,
                        status="completed" if report.audit_complete else "failed",
                        output=f"Detected {report.total_anomalies} anomalies ({report.status}).",
                        confidence=1.0 if report.audit_complete else 0.5,
                        notes=f"chunks={report.metadata.get('processed_chunks', 0)}",
                        execution_time_s=round(max(0.0, clock() - sub_t0), 6),
                    )
                elif is_remediation:
                    res_payload = (
                        resp.result.get("payload", {})
                        if isinstance(resp.result, dict)
                        else {}
                    )
                    beta_status = str(res_payload.get("status", "failure"))
                    res = SubtaskResult(
                        subtask_id=subtask.id,
                        executor=executor_id,
                        status="completed" if beta_status == "success" else "failed",
                        output=str(res_payload.get("summary", "Remediation completed.")),
                        confidence=1.0 if beta_status == "success" else 0.0,
                        notes="Beta sandbox verification",
                        execution_time_s=round(max(0.0, clock() - sub_t0), 6),
                    )
                else:
                    prev_scl = executor.scl_path
                    executor.scl_path = coordinator.worker_scl_path
                    try:
                        prompt_msg = f"Execute subtask: {subtask.title}\n{subtask.description}"
                        worker_out, _ = await executor.run_llm(
                            user_message=prompt_msg,
                            runtime_data={
                                "subtask": subtask.model_dump(mode="json"),
                                "dependency_outputs": dep_outputs,
                            },
                            session_id=session_id,
                            intent=f"exec_{subtask.id}",
                        )
                    finally:
                        executor.scl_path = prev_scl
                    exec_time = max(0.0, clock() - sub_t0)
                    if isinstance(worker_out, dict):
                        res = SubtaskResult(
                            subtask_id=subtask.id,
                            executor=executor_id,
                            status=worker_out.get("status", "completed"),
                            output=str(worker_out.get("output", "")),
                            confidence=float(worker_out.get("confidence", 1.0)),
                            notes=str(worker_out.get("notes", "")),
                            execution_time_s=round(exec_time, 6),
                        )
                    else:
                        res = SubtaskResult(
                            subtask_id=subtask.id,
                            executor=executor_id,
                            status="completed",
                            output=str(worker_out),
                            confidence=1.0,
                            notes="Executed successfully.",
                            execution_time_s=round(exec_time, 6),
                        )

                await coord_client.put(f"subtask_result.{subtask.id}", res.model_dump(mode="json"))
                subtask_results.append(res)

            wall_time = max(0.0, clock() - t0)
            summary = await coordinator.merge_and_summarize(
                plan, assignments, subtask_results, wall_time
            )
    except MaxCallsExceededError:
        error_reason = "max_calls_exceeded"
    except RateLimited:
        error_reason = "rate_limited"
    except Exception as exc:
        if budget is not None and budget.limit_reached:
            error_reason = "max_calls_exceeded"
        else:
            error_reason = f"{type(exc).__name__}: {exc}"

    wall_time = max(0.0, clock() - t0)
    state = await whiteboard.get_state(session_id)
    events = await whiteboard.events(session_id)
    hops = whiteboard.get_hop_count(session_id)

    findings_raw = state.get("findings.v1", {}).get("value")
    findings_list: list[dict[str, Any]] = []
    if isinstance(findings_raw, dict) and isinstance(findings_raw.get("anomalies"), list):
        findings_list = [dict(x) for x in findings_raw["anomalies"] if isinstance(x, dict)]
    elif isinstance(findings_raw, list):
        findings_list = [dict(x) for x in findings_raw if isinstance(x, dict)]

    final_report_raw = state.get("final_report.v1", {}).get("value")
    final_report_dict = dict(final_report_raw) if isinstance(final_report_raw, dict) else None

    schema_repairs = sum(
        int(ev.data.get("repairs", 0))
        for ev in events
        if ev.event_type == "agent.llm_call" and isinstance(ev.data, dict)
    )
    code_repairs = 0
    if final_report_dict and isinstance(final_report_dict.get("metadata"), dict):
        code_repairs = int(final_report_dict["metadata"].get("repairs_attempted", 0))
    total_repairs = schema_repairs + code_repairs

    if error_reason is None and final_report_dict is None:
        error_reason = "missing_final_report"

    all_calls = [*planner_tracked.calls, *alpha_tracked.calls, *beta_tracked.calls]
    exit_code = 0 if error_reason is None and final_report_dict is not None else 1

    return TaskDivisionRunResult(
        exit_code=exit_code,
        summary=summary,
        plan=plan,
        assignments=assignments,
        subtask_results=subtask_results,
        calls=all_calls,
        findings=findings_list,
        final_report=final_report_dict,
        repairs=total_repairs,
        hops=hops,
        subtask_count=len(plan.subtasks) if plan is not None else 0,
        wall_time_s=round(wall_time, 6),
        waited_s=round(wait_acc.waited_s, 6),
        error_reason=error_reason,
    )
