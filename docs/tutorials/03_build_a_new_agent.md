# Tutorial 3: Build a New Agent

In UACP-SCL, agents are autonomous actors defined by an SCL persona contract, registered capabilities, and message handlers that communicate over UACP JSON-RPC 2.0 envelopes.

In this tutorial, you will create a custom agent by subclassing `Agent`, advertising capabilities with `@capability`, reading and writing shared Whiteboard state, and delegating subtasks to peer agents over UACP.

---

## 1. Subclassing `Agent` and Adding Capabilities

Create a module `my_agent.py`:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

from uacp.adapters.base import Adapter
from uacp.agents.base import Agent
from uacp.memory.whiteboard.client import WhiteboardClient
from uacp.protocol.capabilities import capability
from uacp.protocol.messages import Intent, Party, TaskDelegationPayload, UACPMessage
from uacp.protocol.router import Router

SCL_SPEC = Path("examples/financial_auditor.scl")


class ComplianceAuditorAgent(Agent):
    """An agent that inspects transactions using an SCL contract and requests remediation."""

    def __init__(
        self,
        agent_id: str,
        adapter: Adapter,
        whiteboard: WhiteboardClient,
        router: Router,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            scl_path=SCL_SPEC,
            adapter=adapter,
            whiteboard=whiteboard,
            router=router,
        )

    @capability(
        name="compliance_review",
        description="Audits transaction batches for regulatory compliance.",
        complexity_level=3,
        strengths=["compliance", "audit"],
    )
    async def review_compliance(self, batch_id: str) -> dict[str, Any]:
        """Fetch transactions from Whiteboard, audit them via SCL, and persist findings."""
        assert self.whiteboard is not None

        # 1. Read untrusted data from the shared Whiteboard session
        transactions = await self.whiteboard.get(f"ledger.{batch_id}") or []

        # 2. Bind runtime variables to SCL contract and run LLM with schema auto-repair
        result, usage = await self.run_llm(
            user_message=f"Review batch {batch_id} for compliance violations.",
            runtime_data={"runtime": {"payload": {"ledger_v1": transactions}}},
            session_id=self.whiteboard.session_id,
            intent="compliance_review",
        )

        # 3. Write structured results to Whiteboard (advances SHA-256 hash chain)
        await self.whiteboard.put(f"compliance_findings.{batch_id}", result)
        return result if isinstance(result, dict) else {"raw": result}

    async def delegate_remediation(self, batch_id: str) -> None:
        """Delegate remediation to a peer execution agent over UACP Router."""
        assert self.router is not None
        assert self.whiteboard is not None

        message = UACPMessage(
            correlation_id=f"corr-{batch_id}",
            trace_id=f"trace-{batch_id}",
            sender=Party(agent_id=self.agent_id, engine=self.adapter.name if self.adapter else "default"),
            recipient=Party(agent_id="beta", engine="beta_default"),
            intent=Intent.task_delegation,
            payload=TaskDelegationPayload(
                instruction=f"Remediate findings in compliance_findings.{batch_id}",
                whiteboard_session_ref=self.whiteboard.session_id,
                deadline_s=30.0,
            ).model_dump(),
        )

        # Router checks circuit breaker hops before delivering
        response = await self.router.send(message)
        if response.error:
            print(f"Delegation failed ({response.error.code}): {response.error.message}")
```

---

## 2. Registering Agent Capabilities & Routing

Call `agent.register(registry, router)` to publish the agent's `AgentCard` (built automatically from `@capability` decorators and `.scl` specs) and bind its transport message handler:

```python
from uacp.adapters.fake_adapter import FakeAdapter
from uacp.memory.whiteboard.client import WhiteboardClient
from uacp.memory.whiteboard.inmem_backend import InMemoryWhiteboardBackend
from uacp.protocol.capabilities import CapabilityRegistry
from uacp.protocol.router import Router
from uacp.protocol.transport.inproc import InProcessTransport

backend = InMemoryWhiteboardBackend()
session_id = await backend.create_session(ttl_s=3600.0)
wb_client = WhiteboardClient(backend, session_id=session_id, author="compliance_agent")

registry = CapabilityRegistry()
transport = InProcessTransport()
router = Router(whiteboard=backend, transport=transport, registry=registry)

agent = ComplianceAuditorAgent(
    agent_id="compliance_agent",
    adapter=FakeAdapter(script=['{"audit_complete": true, "anomalies": []}']),
    whiteboard=wb_client,
    router=router,
)
agent.register(registry, router)

# Discover registered agents matching capability, strengths, and complexity
matches = registry.find(
    "compliance_review",
    required_strengths=["compliance"],
    required_complexity=3,
)
for match in matches:
    print(f"Matched agent: {match.card.agent_id} (Reason: {match.reason})")
```

---

## 3. Bilateral Negotiation & Complexity Routing

When an agent receives a `uacp.negotiate` proposal through `Router`, `Agent` delegates feasibility evaluation to its configured `NegotiationPolicy`:

- **`DefaultNegotiationPolicy`**:
  1. Verifies `complexity <= capability.complexity_level` (1..5).
  2. Verifies overlap between required capabilities/strengths and the agent's capabilities.
  3. Checks current task load against max load and counter-offers within a maximum of 2 rounds.
- **`ComplexityNegotiationPolicy` (`uacp.agents.task_division`)**:
  - Evaluates subtasks scored `1..10` (`low`: 1–4, `medium`: 5–6, `high`: 7–10).
  - Routes high-complexity tasks ($\ge 7$) to deep-reasoning agents (`alpha`) and offloads low/medium tasks ($< 7$) to fast execution agents (`beta`).
  - Both policies respect the authoritative Circuit Breaker (max 5 hops) and terminate cleanly with `"no_agreement"` if limits are reached.
