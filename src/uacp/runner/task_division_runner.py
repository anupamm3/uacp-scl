"""Multi-agent task division execution runner and single-agent baseline benchmark."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict
from rich.console import Console

from uacp.adapters.base import Adapter, Usage
from uacp.adapters.fake_adapter import FakeAdapter
from uacp.adapters.registry import get_adapter
from uacp.agents.base import Agent
from uacp.agents.task_division import (
    ComplexityNegotiationPolicy,
    DivisionSummary,
    TaskDivisionCoordinator,
    TaskPlan,
)
from uacp.memory.whiteboard.base import WhiteboardBackend
from uacp.memory.whiteboard.client import WhiteboardClient
from uacp.memory.whiteboard.inmem_backend import InMemoryWhiteboardBackend
from uacp.memory.whiteboard.sqlite_backend import SqliteWhiteboardBackend
from uacp.protocol.capabilities import AgentCard, Capability, CapabilityRegistry
from uacp.protocol.transport.inproc import InProcessTransport
from uacp.runner.trace import RunnerTracer, TracingRouter, TracingWhiteboardBackend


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

    session_id = await raw_wb.create_session(ttl_s=3600.0)
    whiteboard = TracingWhiteboardBackend(raw_wb, tracer=tracer)
    client = WhiteboardClient(whiteboard, session_id=session_id, author="coordinator")

    # 2. Setup Transport and Router
    transport = InProcessTransport()
    registry = CapabilityRegistry()
    router = TracingRouter(
        tracer=tracer,
        whiteboard=whiteboard,
        transport=transport,
        registry=registry,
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
