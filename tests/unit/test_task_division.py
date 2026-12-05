"""Unit tests for complexity-based task planning, negotiation policy, and DAG division."""

from __future__ import annotations

import pytest

from uacp.adapters.fake_adapter import FakeAdapter
from uacp.agents.task_division import (
    ComplexityNegotiationPolicy,
    DivisionSummary,
    Subtask,
    TaskPlan,
)
from uacp.protocol.negotiation import AgentNegotiationContext, NegotiationAction
from uacp.runner.task_division_runner import run_single_agent_baseline

# ── 1. DAG Validation & Topological Ordering ────────────────────────────────


def test_task_plan_valid_dag_topological_sort() -> None:
    st1 = Subtask(
        id="st-1",
        title="Extraction",
        description="Extract raw data",
        complexity_score=4,
        complexity_tier="low",
        required_capability="extraction",
        depends_on=[],
        proposed_assignee="beta",
    )
    st2 = Subtask(
        id="st-2",
        title="Analysis",
        description="Analyze patterns",
        complexity_score=8,
        complexity_tier="high",
        required_capability="analysis",
        depends_on=["st-1"],
        proposed_assignee="alpha",
    )
    st3 = Subtask(
        id="st-3",
        title="Report Generation",
        description="Synthesize report",
        complexity_score=5,
        complexity_tier="medium",
        required_capability="reporting",
        depends_on=["st-2"],
        proposed_assignee="beta",
    )

    plan = TaskPlan(task_summary="Test Pipeline", subtasks=[st3, st1, st2])
    ordered = plan.get_topological_order()

    ordered_ids = [s.id for s in ordered]
    assert ordered_ids == ["st-1", "st-2", "st-3"]


def test_task_plan_cyclic_dependency_rejected() -> None:
    st1 = Subtask(
        id="st-1",
        title="A",
        description="Step A",
        complexity_score=5,
        complexity_tier="medium",
        required_capability="capA",
        depends_on=["st-2"],
        proposed_assignee="alpha",
    )
    st2 = Subtask(
        id="st-2",
        title="B",
        description="Step B",
        complexity_score=5,
        complexity_tier="medium",
        required_capability="capB",
        depends_on=["st-1"],
        proposed_assignee="beta",
    )

    with pytest.raises(ValueError, match="Cyclic dependency detected"):
        TaskPlan(task_summary="Cycle", subtasks=[st1, st2])


def test_task_plan_missing_dependency_rejected() -> None:
    st1 = Subtask(
        id="st-1",
        title="A",
        description="Step A",
        complexity_score=3,
        complexity_tier="low",
        required_capability="capA",
        depends_on=["non-existent-subtask"],
        proposed_assignee="alpha",
    )

    with pytest.raises(ValueError, match="depends on non-existent subtask"):
        TaskPlan(task_summary="Missing Dep", subtasks=[st1])


def test_task_plan_self_dependency_rejected() -> None:
    st1 = Subtask(
        id="st-1",
        title="A",
        description="Step A",
        complexity_score=3,
        complexity_tier="low",
        required_capability="capA",
        depends_on=["st-1"],
        proposed_assignee="alpha",
    )

    with pytest.raises(ValueError, match="cannot depend on itself"):
        TaskPlan(task_summary="Self Dep", subtasks=[st1])


def test_task_plan_rejects_more_than_three_subtasks() -> None:
    """TaskPlan rejects overly granular plans exceeding 3 subtasks."""
    subtasks = [
        Subtask(
            id=f"st-{i}",
            title=f"Step {i}",
            description=f"Execute step {i}",
            complexity_score=2,
            complexity_tier="low",
            required_capability="code_generation",
            depends_on=[],
            proposed_assignee="beta",
        )
        for i in range(1, 5)
    ]
    with pytest.raises(ValueError):
        TaskPlan(task_summary="Too many subtasks", subtasks=subtasks)


@pytest.mark.asyncio
async def test_coordinator_consolidates_and_escalates_high_complexity_coding() -> None:
    """Coordinator consolidates >3 subtasks and escalates high-complexity work to alpha."""
    from uacp.agents.base import Agent
    from uacp.agents.task_division import TaskDivisionCoordinator
    from uacp.memory.whiteboard.client import WhiteboardClient
    from uacp.memory.whiteboard.inmem_backend import InMemoryWhiteboardBackend
    from uacp.protocol.capabilities import Capability, CapabilityRegistry
    from uacp.protocol.router import Router
    from uacp.protocol.transport.inproc import InProcessTransport

    too_many = {
        "task_summary": "Overly granular plan",
        "subtasks": [
            {
                "id": f"subtask-{i}",
                "title": f"Micro step {i}",
                "description": f"Check item {i}",
                "complexity_score": 3,
                "complexity_tier": "low",
                "required_capability": "code_generation",
                "estimated_tokens": 200,
                "depends_on": [],
                "proposed_assignee": "beta",
            }
            for i in range(1, 5)
        ],
    }
    consolidated = {
        "task_summary": "Coarse 1-subtask high-complexity coding plan",
        "subtasks": [
            {
                "id": "subtask-1",
                "title": "Complex core patch",
                "description": "Write and verify complex patch.",
                "complexity_score": 8,
                "complexity_tier": "high",
                "required_capability": "code_generation",
                "estimated_tokens": 900,
                "depends_on": [],
                "proposed_assignee": "beta",
            }
        ],
    }

    wb_raw = InMemoryWhiteboardBackend()
    sid = await wb_raw.create_session(ttl_s=3600.0, max_hops=10)
    wb = WhiteboardClient(wb_raw, session_id=sid, author="coordinator")
    transport = InProcessTransport()
    registry = CapabilityRegistry()
    router = Router(whiteboard=wb_raw, transport=transport, registry=registry)

    planner_adapter = FakeAdapter(script=[too_many, consolidated])
    alpha = Agent(
        agent_id="alpha",
        adapter=planner_adapter,
        capabilities=[Capability(name="financial_audit", complexity_level=5)],
        negotiation_policy=ComplexityNegotiationPolicy(high_complexity_threshold=7),
    )
    beta = Agent(
        agent_id="beta",
        adapter=FakeAdapter(),
        capabilities=[Capability(name="code_generation", complexity_level=3)],
        negotiation_policy=ComplexityNegotiationPolicy(high_complexity_threshold=7),
    )
    async def _ack(_req: object) -> dict[str, str]:
        return {"status": "ok"}

    transport.register_agent("alpha", _ack)
    transport.register_agent("beta", _ack)

    coord = TaskDivisionCoordinator(
        planner_agent=alpha,
        worker_agents={"alpha": alpha, "beta": beta},
        router=router,
        whiteboard=wb,
    )
    plan = await coord.decompose_task("Patch complex pipeline")
    assert len(plan.subtasks) == 1

    assignments = await coord.negotiate_assignments(plan)
    assert len(assignments) == 1
    assert assignments[0].assigned_to == "alpha"


# ── 2. ComplexityNegotiationPolicy ──────────────────────────────────────────


def test_policy_high_complexity_routes_to_alpha() -> None:
    policy = ComplexityNegotiationPolicy(high_complexity_threshold=7)

    high_task = {
        "subtask_id": "st-deep",
        "complexity_score": 9,
        "complexity_tier": "high",
        "required_capability": "reasoning",
    }

    # If proposed to Beta (execution agent) -> Counter suggesting Alpha
    beta_context = AgentNegotiationContext(
        agent_id="beta",
        complexity_level=2,
        capabilities=["reasoning"],
        current_load=1,
    )
    decision = policy.evaluate(high_task, beta_context, round_num=1)
    assert decision.action == NegotiationAction.counter
    assert decision.reason_code == "COMPLEXITY_TIER_MISMATCH"
    assert decision.modified_constraints is not None
    assert decision.modified_constraints.get("proposed_assignee") == "alpha"

    # If proposed to Alpha (high reasoning agent) -> Accept
    alpha_context = AgentNegotiationContext(
        agent_id="alpha",
        complexity_level=5,
        capabilities=["reasoning"],
        current_load=1,
    )
    decision_alpha = policy.evaluate(high_task, alpha_context, round_num=1)
    assert decision_alpha.action == NegotiationAction.accept
    assert decision_alpha.reason_code == "ALIGNMENT_ACCEPTED"


def test_policy_low_complexity_accepted_by_beta() -> None:
    policy = ComplexityNegotiationPolicy(high_complexity_threshold=7)

    low_task = {
        "subtask_id": "st-quick",
        "complexity_score": 3,
        "complexity_tier": "low",
        "required_capability": "scripting",
    }

    beta_context = AgentNegotiationContext(
        agent_id="beta",
        complexity_level=2,
        capabilities=["scripting"],
        current_load=0,
    )
    decision = policy.evaluate(low_task, beta_context, round_num=1)
    assert decision.action == NegotiationAction.accept


def test_policy_capability_mismatch_counters() -> None:
    policy = ComplexityNegotiationPolicy()

    task = {
        "subtask_id": "st-math",
        "complexity_score": 5,
        "complexity_tier": "medium",
        "required_capability": "heavy_calc",
    }

    context = AgentNegotiationContext(
        agent_id="beta",
        complexity_level=2,
        capabilities=["string_format"],  # missing heavy_calc
        current_load=0,
    )
    decision = policy.evaluate(task, context, round_num=1)
    assert decision.action == NegotiationAction.counter
    assert decision.reason_code == "CAPABILITY_MISMATCH"


def test_policy_load_exceeded_counters() -> None:
    policy = ComplexityNegotiationPolicy(max_load=2)

    task = {
        "subtask_id": "st-task",
        "complexity_score": 4,
        "complexity_tier": "low",
        "required_capability": "basic",
    }

    overloaded_context = AgentNegotiationContext(
        agent_id="beta",
        complexity_level=2,
        capabilities=["basic"],
        current_load=3,  # > max_load
    )
    decision = policy.evaluate(task, overloaded_context, round_num=1)
    assert decision.action == NegotiationAction.counter
    assert decision.reason_code == "LOAD_EXCEEDED"


def test_policy_max_rounds_reached() -> None:
    policy = ComplexityNegotiationPolicy(max_rounds=2)
    task = {"subtask_id": "st-1", "complexity_score": 8}
    context = AgentNegotiationContext(agent_id="beta", complexity_level=2)

    decision = policy.evaluate(task, context, round_num=3)
    assert decision.action == NegotiationAction.no_agreement
    assert decision.reason_code == "MAX_ROUNDS_REACHED"


# ── 3. DivisionSummary Metrics & Models ──────────────────────────────────────


def test_division_summary_model() -> None:
    summary = DivisionSummary(
        task_summary="Summary of audit",
        total_subtasks=3,
        subtasks_per_agent={"alpha": 2, "beta": 1},
        avg_complexity_per_agent={"alpha": 8.0, "beta": 4.0},
        negotiation_rounds=1,
        total_hops=4,
        total_tokens={"alpha": 2500, "beta": 800},
        repairs=0,
        wall_time_seconds=1.45,
        completion_rate=1.0,
        merged_output="Final combined audit report",
    )

    assert summary.total_subtasks == 3
    assert summary.subtasks_per_agent["alpha"] == 2
    assert summary.avg_complexity_per_agent["alpha"] == 8.0
    assert summary.completion_rate == 1.0


# ── 4. Single-Agent Baseline Helper ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_single_agent_baseline_execution() -> None:
    mock_reply = {
        "subtask_id": "single-agent-monolith",
        "status": "completed",
        "output": "Baseline single agent performed all steps in one prompt.",
        "confidence": 0.85,
        "notes": "No delegation used.",
    }
    fake_adapter = FakeAdapter(script=[mock_reply])

    res = await run_single_agent_baseline(
        task="Audit full ledger monolithic",
        adapter=fake_adapter,
        scl_path="examples/task_worker.scl",
    )

    assert res.passed_schema
    assert "performed all steps in one prompt" in res.output
    assert res.confidence == 0.85
    assert res.wall_time_seconds >= 0.0
