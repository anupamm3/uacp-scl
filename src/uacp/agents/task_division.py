"""Complexity-based multi-agent task planning, division, and negotiation.

This module implements Step 26:
- Pydantic models for subtasks, DAG task plans, assignments, results, and division summary.
- ComplexityNegotiationPolicy routing high-complexity tasks to deep-reasoning agents and
  low/medium complexity tasks to fast/execution agents with bilateral negotiation.
- TaskDivisionCoordinator orchestrating decomposition, negotiation, DAG execution, and merging.
"""

from __future__ import annotations

import collections
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from uacp.adapters.enforcer import OutputViolation
from uacp.agents.base import Agent
from uacp.memory.whiteboard.client import WhiteboardClient
from uacp.protocol.messages import Intent, Party, UACPMessage
from uacp.protocol.negotiation import (
    AgentNegotiationContext,
    NegotiationAction,
    NegotiationDecision,
    NegotiationPolicy,
    NegotiationProposal,
)
from uacp.protocol.router import Router

ComplexityTier = Literal["low", "medium", "high"]


# ── 1. Models ───────────────────────────────────────────────────────────────


class Subtask(BaseModel):
    """Individual decomposed subtask with complexity scoring and dependency declarations."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(..., description="Unique subtask identifier (e.g., 'subtask-1').")
    title: str = Field(..., description="Short descriptive name.")
    description: str = Field(..., description="Detailed execution instructions.")
    complexity_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="Complexity score from 1 (trivial) to 10 (hardest).",
    )
    complexity_tier: ComplexityTier = Field(
        ...,
        description="Tier category: 'low' (1-4), 'medium' (5-6), 'high' (7-10).",
    )
    required_capability: str = Field(
        ...,
        description="Required capability name advertised by candidate agents.",
    )
    estimated_tokens: int = Field(
        default=800,
        ge=1,
        description="Estimated token consumption budget.",
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="List of subtask IDs that must complete before this subtask runs.",
    )
    proposed_assignee: str = Field(
        ...,
        description="Proposed agent ID for executing this subtask.",
    )


class TaskPlan(BaseModel):
    """Decomposed multi-agent execution plan structured as a Directed Acyclic Graph (DAG)."""

    model_config = ConfigDict(extra="ignore")

    task_summary: str = Field(..., description="High-level summary of the overall task.")
    subtasks: list[Subtask] = Field(
        ...,
        min_length=1,
        max_length=3,
        description="Ordered list of 1 to 3 coarse, cohesive subtasks forming a DAG.",
    )

    @model_validator(mode="after")
    def validate_dag_structure(self) -> TaskPlan:
        """Ensure dependencies reference valid subtasks and contain no cycles."""
        subtask_map = {st.id: st for st in self.subtasks}

        # 1. Check all depends_on references exist
        for st in self.subtasks:
            for dep in st.depends_on:
                if dep not in subtask_map:
                    raise ValueError(
                        f"Subtask '{st.id}' depends on non-existent subtask '{dep}'."
                    )
                if dep == st.id:
                    raise ValueError(f"Subtask '{st.id}' cannot depend on itself.")

        # 2. Check for cycles via topological sort (Kahn's algorithm)
        in_degree: dict[str, int] = {st.id: 0 for st in self.subtasks}
        dependents: dict[str, list[str]] = collections.defaultdict(list)

        for st in self.subtasks:
            in_degree[st.id] = len(st.depends_on)
            for dep in st.depends_on:
                dependents[dep].append(st.id)

        queue = collections.deque([st.id for st in self.subtasks if in_degree[st.id] == 0])
        visited_count = 0

        while queue:
            node = queue.popleft()
            visited_count += 1
            for child in dependents[node]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)

        if visited_count != len(self.subtasks):
            cyclic = [sid for sid, deg in in_degree.items() if deg > 0]
            raise ValueError(
                f"Cyclic dependency detected in TaskPlan: unresolved subtasks {cyclic}."
            )

        return self

    def get_topological_order(self) -> list[Subtask]:
        """Return subtasks sorted in topological execution order (dependencies first)."""
        subtask_map = {st.id: st for st in self.subtasks}
        in_degree: dict[str, int] = {st.id: len(st.depends_on) for st in self.subtasks}
        dependents: dict[str, list[str]] = collections.defaultdict(list)

        for st in self.subtasks:
            for dep in st.depends_on:
                dependents[dep].append(st.id)

        queue = collections.deque([st.id for st in self.subtasks if in_degree[st.id] == 0])
        ordered: list[Subtask] = []

        while queue:
            node = queue.popleft()
            ordered.append(subtask_map[node])
            for child in dependents[node]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)

        return ordered


class SubtaskAssignment(BaseModel):
    """Agreed assignment binding a subtask to an executing agent."""

    model_config = ConfigDict(extra="ignore")

    subtask_id: str = Field(..., description="Identifier of the assigned subtask.")
    assigned_to: str = Field(..., description="Agent ID assigned to execute.")
    complexity_score: int = Field(..., ge=1, le=10)
    complexity_tier: ComplexityTier
    negotiation_rounds: int = Field(default=1, ge=1)
    status: str = Field(default="assigned")


class SubtaskResult(BaseModel):
    """Execution outcome produced by an agent for a specific subtask."""

    model_config = ConfigDict(extra="ignore")

    subtask_id: str
    executor: str
    status: Literal["completed", "failed"] = "completed"
    output: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    notes: str = ""
    schema_fallback: bool = False
    execution_time_s: float = 0.0


def _has_meaningful_prose_or_code(text: str) -> bool:
    """Return True if raw fallback text holds substantial prose or Python code."""
    stripped = text.strip()
    if len(stripped) < 20:
        return False
    # Reject bare JSON/slice array fragments such as "[-1]" or "{}"
    if (stripped.startswith("[") and stripped.endswith("]")) or (
        stripped.startswith("{") and stripped.endswith("}")
    ):
        return False
    return any(ch.isspace() for ch in stripped) or any(
        token in stripped for token in ("def ", "class ", "import ", "return ", "pytest", "\n")
    )


async def execute_worker_subtask(
    *,
    executor: Agent,
    executor_id: str,
    worker_scl_path: Path,
    subtask: Subtask,
    dependency_outputs: dict[str, Any],
    session_id: str | None,
    clock: Callable[[], float] = time.perf_counter,
    allow_prose_code_fallback: bool = True,
) -> SubtaskResult:
    """Execute a worker subtask via SCL contract, with optional prose/code fallback.

    For general text/code subtasks (non-ledger/non-benchmark), if JSON schema wrapping
    still fails after max repairs yet the model produced valid prose or Python code,
    wraps the raw deliverable cleanly with ``schema_fallback=True`` instead of crashing
    interactive runs. Empty or trivial fragments still raise ``OutputViolation``.
    """
    prev_scl = executor.scl_path
    executor.scl_path = worker_scl_path
    t0 = clock()
    try:
        try:
            worker_output, _ = await executor.run_llm(
                user_message=f"Execute subtask: {subtask.title}\n{subtask.description}",
                runtime_data={
                    "subtask": subtask.model_dump(mode="json"),
                    "dependency_outputs": dependency_outputs,
                },
                session_id=session_id,
                intent=f"exec_{subtask.id}",
            )
        except OutputViolation as exc:
            raw_text = (exc.raw_text or "").strip()
            if not allow_prose_code_fallback or not _has_meaningful_prose_or_code(raw_text):
                raise
            exec_time = max(0.0, clock() - t0)
            return SubtaskResult(
                subtask_id=subtask.id,
                executor=executor_id,
                status="completed",
                output=raw_text,
                confidence=0.75,
                notes=(
                    "schema_fallback=True (wrapped raw prose/code after repair exhaustion): "
                    f"{exc}"
                ),
                schema_fallback=True,
                execution_time_s=round(exec_time, 6),
            )
    finally:
        executor.scl_path = prev_scl

    exec_time = max(0.0, clock() - t0)
    if isinstance(worker_output, dict):
        return SubtaskResult(
            subtask_id=subtask.id,
            executor=executor_id,
            status=worker_output.get("status", "completed"),
            output=str(worker_output.get("output", "")),
            confidence=float(worker_output.get("confidence", 1.0)),
            notes=str(worker_output.get("notes", "")),
            schema_fallback=False,
            execution_time_s=round(exec_time, 6),
        )
    return SubtaskResult(
        subtask_id=subtask.id,
        executor=executor_id,
        status="completed",
        output=str(worker_output),
        confidence=1.0,
        notes="Executed successfully.",
        schema_fallback=False,
        execution_time_s=round(exec_time, 6),
    )


class DivisionSummary(BaseModel):
    """Comprehensive performance and division metrics for the multi-agent task run."""

    model_config = ConfigDict(extra="ignore")

    task_summary: str
    total_subtasks: int
    subtasks_per_agent: dict[str, int]
    avg_complexity_per_agent: dict[str, float]
    negotiation_rounds: int
    total_hops: int
    total_tokens: dict[str, int]
    repairs: int
    wall_time_seconds: float
    completion_rate: float
    merged_output: str


# ── 2. Complexity-Aware Negotiation Policy ──────────────────────────────────


class ComplexityNegotiationPolicy(NegotiationPolicy):
    """Negotiation policy balancing task complexity against agent cognitive tier and capacity.

    Routing Principles:
    - High complexity (score >= 7 or tier == 'high'): Assigned to high-reasoning agent ('alpha').
      If assigned to a fast agent ('beta'), Beta counters proposing reassignment to 'alpha'.
    - Low/Medium complexity: Preferred for fast/execution agent ('beta') to optimize latency.
      If assigned to 'alpha' and 'beta' is available, 'alpha' may counter to delegate to 'beta'.
    - Capacity & Capabilities: If agent lacks required capability or exceeds max load, it counters
      with alternative routing or modified constraints.
    """

    def __init__(
        self,
        max_load: int = 5,
        max_rounds: int = 2,
        high_complexity_threshold: int = 7,
    ) -> None:
        self.max_load = max_load
        self.max_rounds = max_rounds
        self.high_complexity_threshold = high_complexity_threshold

    def evaluate(
        self,
        proposal: NegotiationProposal | Any,
        context: AgentNegotiationContext,
        round_num: int = 1,
    ) -> NegotiationDecision:
        """Evaluate a subtask assignment proposal against agent tier and capabilities."""
        if round_num > self.max_rounds:
            return NegotiationDecision(
                action=NegotiationAction.no_agreement,
                reason_code="MAX_ROUNDS_REACHED",
                reason=f"Exceeded maximum negotiation rounds ({self.max_rounds}).",
                round=round_num,
            )

        # Extract proposal metadata
        p_dict: dict[str, Any] = {}
        if isinstance(proposal, dict):
            p_dict = proposal
        elif hasattr(proposal, "model_dump"):
            p_dict = proposal.model_dump()
        else:
            p_dict = getattr(proposal, "__dict__", {})

        subtask_id = str(p_dict.get("subtask_id", ""))
        score = int(p_dict.get("complexity_score", p_dict.get("difficulty", 5)))
        tier = str(p_dict.get("complexity_tier", "medium")).lower()
        req_cap = str(p_dict.get("required_capability", ""))
        est_tokens = int(p_dict.get("token_budget", p_dict.get("estimated_tokens", 800)))

        agent_id = context.agent_id.lower()
        is_high_reasoning = "alpha" in agent_id or context.complexity_level >= 4
        is_high_complexity = score >= self.high_complexity_threshold or tier == "high"

        # Rule 1: High complexity assigned to non-high-reasoning agent -> Counter to Alpha
        if is_high_complexity and not is_high_reasoning:
            revised = dict(p_dict)
            revised["proposed_assignee"] = "alpha"
            return NegotiationDecision(
                action=NegotiationAction.counter,
                proposal=None,
                modified_constraints={
                    "proposed_assignee": "alpha",
                    "reason": f"High complexity score {score} requires high reasoning (Alpha).",
                },
                reason_code="COMPLEXITY_TIER_MISMATCH",
                reason=(
                    f"Agent '{context.agent_id}' has complexity limit < {score}. "
                    "Recommending reassignment to 'alpha'."
                ),
                round=round_num,
            )

        # Rule 2: Agent capability check
        if req_cap and context.capabilities and req_cap not in context.capabilities:
            alt_agent = "beta" if is_high_reasoning else "alpha"
            return NegotiationDecision(
                action=NegotiationAction.counter,
                proposal=None,
                modified_constraints={
                    "proposed_assignee": alt_agent,
                    "required_capability": req_cap,
                },
                reason_code="CAPABILITY_MISMATCH",
                reason=f"Agent '{context.agent_id}' lacks capability '{req_cap}'.",
                round=round_num,
            )

        # Rule 3: Load ceiling check
        if context.current_load >= self.max_load:
            alt_agent = "beta" if is_high_reasoning else "alpha"
            return NegotiationDecision(
                action=NegotiationAction.counter,
                proposal=None,
                modified_constraints={
                    "proposed_assignee": alt_agent,
                    "reason": "Agent capacity reached ceiling.",
                },
                reason_code="LOAD_EXCEEDED",
                reason=(
                    f"Agent '{context.agent_id}' load ({context.current_load}) "
                    f">= max ({self.max_load})."
                ),
                round=round_num,
            )

        # Rule 4: Match accepted
        return NegotiationDecision(
            action=NegotiationAction.accept,
            reason_code="ALIGNMENT_ACCEPTED",
            reason=(
                f"Agent '{context.agent_id}' accepted subtask '{subtask_id}' "
                f"(score={score}, tier={tier}, tokens={est_tokens})."
            ),
            round=round_num,
        )


# ── 3. Task Division Coordinator ─────────────────────────────────────────────


class TaskDivisionCoordinator:
    """Orchestrates decomposition, negotiation, DAG execution, and merging across agents."""

    def __init__(
        self,
        planner_agent: Agent,
        worker_agents: dict[str, Agent],
        router: Router,
        whiteboard: WhiteboardClient,
        planner_scl_path: str | Path = "examples/task_planner.scl",
        worker_scl_path: str | Path = "examples/task_worker.scl",
    ) -> None:
        self.planner = planner_agent
        self.workers = worker_agents
        self.router = router
        self.whiteboard = whiteboard
        self.planner_scl_path = Path(planner_scl_path)
        self.worker_scl_path = Path(worker_scl_path)

    async def decompose_task(self, task_description: str) -> TaskPlan:
        """Decompose a high-level task into a validated TaskPlan DAG via planner SCL."""
        # Build agent cards summary for planner variable binding
        agent_summaries: list[dict[str, Any]] = []
        for aid, agent in self.workers.items():
            card = agent.get_card() if hasattr(agent, "get_card") else None
            role = card.role if card else aid
            caps = (
                [c.name for c in card.capabilities]
                if card
                else [c.name for c in agent.capabilities]
            )
            agent_summaries.append({"agent_id": aid, "role": role, "capabilities": caps})

        runtime_data = {
            "task_description": task_description,
            "agent_cards": agent_summaries,
        }

        # Override planner scl_path if needed
        prev_scl = self.planner.scl_path
        self.planner.scl_path = self.planner_scl_path
        try:
            parsed_output, _ = await self.planner.run_llm(
                user_message=f"Decompose the following task: {task_description}",
                runtime_data=runtime_data,
                session_id=self.whiteboard.session_id,
                intent="task_planning",
            )
            if (
                isinstance(parsed_output, dict)
                and isinstance(parsed_output.get("subtasks"), list)
                and len(parsed_output["subtasks"]) > 3
            ):
                count = len(parsed_output["subtasks"])
                parsed_output, _ = await self.planner.run_llm(
                    user_message=(
                        f"Your previous plan produced {count} subtasks, exceeding the maximum of "
                        f"3 coarse subtasks. Consolidate the plan for the task below into 1 to 3 "
                        f"cohesive subtasks (never split checks per anomaly type or rule). Route "
                        f"deep diagnosis/auditing to 'alpha' (complexity_score 7-10) and bounded "
                        f"code/testing/remediation to 'beta' (complexity_score 1-4).\n\n"
                        f"Task: {task_description}"
                    ),
                    runtime_data=runtime_data,
                    session_id=self.whiteboard.session_id,
                    intent="task_planning_consolidate",
                )
        finally:
            self.planner.scl_path = prev_scl

        if isinstance(parsed_output, dict):
            plan = TaskPlan.model_validate(parsed_output)
        else:
            raise ValueError(f"Planner did not produce a valid dictionary output: {parsed_output}")

        # Persist plan to Whiteboard
        await self.whiteboard.put("task_plan.v1", plan.model_dump(mode="json"))
        return plan

    @staticmethod
    def _agent_complexity_level(agent_id: str, agent: Agent) -> int:
        """Resolve an agent's effective complexity_level from its card or capabilities."""
        card = agent.get_card() if hasattr(agent, "get_card") else None
        if card is not None and card.capabilities:
            return int(max(c.complexity_level for c in card.capabilities))
        if getattr(agent, "capabilities", None):
            return int(max(c.complexity_level for c in agent.capabilities))
        return 5 if "alpha" in agent_id.lower() else 3

    def _highest_level_available_worker(self) -> str:
        """Select the highest-level non-overloaded worker as an escalation fallback."""
        ranked = sorted(
            self.workers.items(),
            key=lambda item: (
                item[1].current_load >= 5,
                -self._agent_complexity_level(item[0], item[1]),
                item[1].current_load,
                item[0],
            ),
        )
        return ranked[0][0]

    async def negotiate_assignments(self, plan: TaskPlan) -> list[SubtaskAssignment]:
        """Conduct bilateral UACP negotiation to finalize agent assignments."""
        assignments: list[SubtaskAssignment] = []
        session_id = self.whiteboard.session_id

        for subtask in plan.subtasks:
            # High-complexity default assignment routing
            preferred_assignee = (
                "alpha"
                if subtask.complexity_score >= 7 or subtask.complexity_tier == "high"
                else subtask.proposed_assignee
            )
            if preferred_assignee not in self.workers:
                preferred_assignee = next(iter(self.workers.keys()))

            target_agent = self.workers[preferred_assignee]
            policy = target_agent.negotiation_policy or ComplexityNegotiationPolicy()

            # Construct negotiation proposal payload
            proposal_dict = {
                "subtask_id": subtask.id,
                "title": subtask.title,
                "description": subtask.description,
                "complexity_score": subtask.complexity_score,
                "complexity_tier": subtask.complexity_tier,
                "required_capability": subtask.required_capability,
                "estimated_tokens": subtask.estimated_tokens,
                "proposed_assignee": preferred_assignee,
            }

            # Wrap in UACP negotiate message
            neg_msg = UACPMessage(
                correlation_id=session_id,
                trace_id=f"neg-{subtask.id}",
                sender=Party(agent_id=self.planner.agent_id),
                recipient=Party(agent_id=preferred_assignee),
                intent=Intent.negotiate,
                payload={
                    "task": subtask.title,
                    "action": "propose",
                    "round": 1,
                    "constraints": proposal_dict,
                    "whiteboard_session_ref": session_id,
                },
            )

            # Send over UACP router
            await self.router.send(neg_msg, session_id=session_id)

            # Evaluate with policy
            context = AgentNegotiationContext(
                agent_id=preferred_assignee,
                complexity_level=self._agent_complexity_level(preferred_assignee, target_agent),
                strengths=[c.name for c in target_agent.capabilities],
                current_load=target_agent.current_load,
                capabilities=[c.name for c in target_agent.capabilities],
            )
            decision = policy.evaluate(proposal_dict, context, round_num=1)

            final_assignee = preferred_assignee
            rounds_taken = 1

            if decision.action == NegotiationAction.counter:
                # Propose to counter-assigned agent in round 2
                rounds_taken = 2
                alt_assignee = (
                    decision.modified_constraints.get("proposed_assignee", "alpha")
                    if decision.modified_constraints
                    else "alpha"
                )
                if alt_assignee in self.workers:
                    alt_agent = self.workers[alt_assignee]
                    alt_policy = alt_agent.negotiation_policy or ComplexityNegotiationPolicy()
                    alt_context = AgentNegotiationContext(
                        agent_id=alt_assignee,
                        complexity_level=self._agent_complexity_level(alt_assignee, alt_agent),
                        strengths=[c.name for c in alt_agent.capabilities],
                        current_load=alt_agent.current_load,
                        capabilities=[c.name for c in alt_agent.capabilities],
                    )
                    alt_decision = alt_policy.evaluate(proposal_dict, alt_context, round_num=2)
                    if alt_decision.action == NegotiationAction.accept:
                        final_assignee = alt_assignee
                    else:
                        final_assignee = self._highest_level_available_worker()
                else:
                    final_assignee = self._highest_level_available_worker()

            assignments.append(
                SubtaskAssignment(
                    subtask_id=subtask.id,
                    assigned_to=final_assignee,
                    complexity_score=subtask.complexity_score,
                    complexity_tier=subtask.complexity_tier,
                    negotiation_rounds=rounds_taken,
                    status="assigned",
                )
            )

        # Persist agreed assignments to Whiteboard
        await self.whiteboard.put(
            "assignments.v1",
            [a.model_dump(mode="json") for a in assignments],
        )
        return assignments

    async def execute_plan(
        self,
        plan: TaskPlan,
        assignments: list[SubtaskAssignment],
    ) -> list[SubtaskResult]:
        """Execute subtasks respecting DAG dependencies and persist results to Whiteboard."""
        assignment_map = {a.subtask_id: a.assigned_to for a in assignments}
        ordered_subtasks = plan.get_topological_order()
        results: list[SubtaskResult] = []
        session_id = self.whiteboard.session_id

        for subtask in ordered_subtasks:
            executor_id = assignment_map.get(subtask.id, subtask.proposed_assignee)
            executor = self.workers.get(executor_id, self.planner)

            # 1. Fetch outputs of prior dependencies from Whiteboard
            dep_outputs: dict[str, Any] = {}
            for dep_id in subtask.depends_on:
                try:
                    val = await self.whiteboard.get(f"subtask_result.{dep_id}")
                    if isinstance(val, dict):
                        dep_outputs[dep_id] = val.get("output", "")
                    elif val is not None:
                        dep_outputs[dep_id] = str(val)
                except KeyError:
                    pass

            # 2. Transmit UACP task_delegation message
            del_msg = UACPMessage(
                correlation_id=session_id,
                trace_id=f"exec-{subtask.id}",
                sender=Party(agent_id=self.planner.agent_id),
                recipient=Party(agent_id=executor_id),
                intent=Intent.task_delegation,
                payload={
                    "instruction": subtask.description,
                    "task_id": subtask.id,
                    "task_description": subtask.description,
                    "dependency_outputs": dep_outputs,
                    "whiteboard_session_ref": session_id,
                },
            )
            await self.router.send(del_msg, session_id=session_id)

            # 3. Execute subtask through worker agent using worker SCL contract
            res = await execute_worker_subtask(
                executor=executor,
                executor_id=executor_id,
                worker_scl_path=self.worker_scl_path,
                subtask=subtask,
                dependency_outputs=dep_outputs,
                session_id=session_id,
                allow_prose_code_fallback=True,
            )

            # 4. Write individual subtask result to Whiteboard
            await self.whiteboard.put(
                f"subtask_result.{subtask.id}",
                res.model_dump(mode="json"),
            )
            results.append(res)

        return results

    async def merge_and_summarize(
        self,
        plan: TaskPlan,
        assignments: list[SubtaskAssignment],
        results: list[SubtaskResult],
        wall_time_s: float,
    ) -> DivisionSummary:
        """Merge all executed subtask outputs and produce comprehensive run metrics."""
        # 1. Merge text outputs in dependency order
        merged_blocks: list[str] = [f"=== Task Summary: {plan.task_summary} ==="]
        for res in results:
            hdr = f"--- Subtask: {res.subtask_id} ({res.executor}, {res.status}) ---"
            merged_blocks.append(f"\n{hdr}\n{res.output}")
        merged_output = "\n".join(merged_blocks)

        # 2. Calculate agent distributions
        subtasks_per_agent: dict[str, int] = collections.defaultdict(int)
        complexities_per_agent: dict[str, list[int]] = collections.defaultdict(list)
        for a in assignments:
            subtasks_per_agent[a.assigned_to] += 1
            complexities_per_agent[a.assigned_to].append(a.complexity_score)

        avg_complexity_per_agent: dict[str, float] = {}
        for aid, scores in complexities_per_agent.items():
            avg_complexity_per_agent[aid] = round(sum(scores) / len(scores), 2) if scores else 0.0

        # 3. Retrieve session hop count
        current_hop = await self.whiteboard.backend.incr_hop(self.whiteboard.session_id)

        # 4. Tally token metrics and repairs across all participating agents
        total_tokens: dict[str, int] = {}
        repairs_total = 0
        all_agents = [self.planner, *list(self.workers.values())]
        for ag in all_agents:
            if hasattr(ag, "adapter") and ag.adapter:
                ag_tokens = getattr(ag.adapter, "total_output_tokens", 0) + getattr(
                    ag.adapter, "total_input_tokens", 0
                )
                total_tokens[ag.agent_id] = ag_tokens

        completed_count = sum(1 for r in results if r.status == "completed")
        completion_rate = round(completed_count / len(results), 2) if results else 1.0
        max_rounds = max((a.negotiation_rounds for a in assignments), default=1)

        summary = DivisionSummary(
            task_summary=plan.task_summary,
            total_subtasks=len(plan.subtasks),
            subtasks_per_agent=dict(subtasks_per_agent),
            avg_complexity_per_agent=avg_complexity_per_agent,
            negotiation_rounds=max_rounds,
            total_hops=current_hop,
            total_tokens=total_tokens,
            repairs=repairs_total,
            wall_time_seconds=round(wall_time_s, 2),
            completion_rate=completion_rate,
            merged_output=merged_output,
        )

        # Write merged result and summary to Whiteboard
        await self.whiteboard.put("merged_result.v1", merged_output)
        await self.whiteboard.put("division_summary.v1", summary.model_dump(mode="json"))
        return summary

    async def run(self, task_description: str) -> DivisionSummary:
        """Full end-to-end task decomposition, negotiation, DAG execution, and merging."""
        t0 = time.perf_counter()
        plan = await self.decompose_task(task_description)
        assignments = await self.negotiate_assignments(plan)
        results = await self.execute_plan(plan, assignments)
        wall_time = time.perf_counter() - t0
        return await self.merge_and_summarize(plan, assignments, results, wall_time)
