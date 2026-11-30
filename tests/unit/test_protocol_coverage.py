"""Targeted unit tests to harden coverage of src/uacp/protocol modules."""

from __future__ import annotations

from typing import Any, cast

import pytest

from uacp.memory.whiteboard.inmem_backend import InMemoryWhiteboardBackend
from uacp.protocol.capabilities import AgentCard, Capability, CapabilityRegistry
from uacp.protocol.circuit_breaker import CircuitBreaker
from uacp.protocol.jsonrpc import JSONRPCError, JSONRPCErrorCode, JSONRPCRequest, JSONRPCResponse
from uacp.protocol.messages import (
    Intent,
    NegotiatePayload,
    Party,
    UACPMessage,
)
from uacp.protocol.negotiation import (
    AgentNegotiationContext,
    DefaultNegotiationPolicy,
    NegotiationAction,
)
from uacp.protocol.router import Router
from uacp.protocol.transport.inproc import InProcessTransport


@pytest.mark.asyncio
async def test_router_error_branches() -> None:
    """Test router parsing and routing error edge cases."""
    whiteboard = InMemoryWhiteboardBackend()
    session_id = await whiteboard.create_session(ttl_s=60.0)
    transport = InProcessTransport()
    router = Router(transport=transport, whiteboard=whiteboard)

    # 1. Non-dict, non-message input
    res_bad_type = await router.send(cast(Any, 12345))
    assert res_bad_type.error is not None
    assert res_bad_type.error.code == JSONRPCErrorCode.INVALID_REQUEST

    # 2. Dict input with invalid UACP schema
    res_bad_dict = await router.send({"some_key": "some_value"})
    assert res_bad_dict.error is not None
    assert res_bad_dict.error.code == JSONRPCErrorCode.INVALID_PARAMS

    # 3. Message with invalid payload contract schema
    bad_msg = UACPMessage(
        sender=Party(agent_id="agent-a", engine="test"),
        recipient=Party(agent_id="agent-b", engine="test"),
        intent=Intent.task_delegation,
        payload={"missing_required_instruction": 123},
        correlation_id=session_id,
        trace_id="trace-1",
    )
    res_bad_schema = await router.send(bad_msg)
    assert res_bad_schema.error is not None
    assert res_bad_schema.error.code == JSONRPCErrorCode.SCHEMA_VIOLATION

    # 4. Route to capability without registry
    cap_msg = UACPMessage(
        sender=Party(agent_id="agent-a", engine="test"),
        recipient=Party(capability="audit_capability"),
        intent=Intent.heartbeat,
        payload={},
        correlation_id=session_id,
        trace_id="trace-2",
    )
    res_no_reg = await router.send(cap_msg)
    assert res_no_reg.error is not None
    assert res_no_reg.error.code == JSONRPCErrorCode.CAPABILITY_NOT_FOUND

    # 5. Route to capability with registry but capability not found
    registry = CapabilityRegistry()
    router_with_reg = Router(transport=transport, whiteboard=whiteboard, registry=registry)
    res_cap_missing = await router_with_reg.send(cap_msg)
    assert res_cap_missing.error is not None
    assert res_cap_missing.error.code == JSONRPCErrorCode.CAPABILITY_NOT_FOUND


@pytest.mark.asyncio
async def test_circuit_breaker_edge_cases() -> None:
    """Test circuit breaker quota hook failures and halted state queries."""
    whiteboard = InMemoryWhiteboardBackend()
    session_id = await whiteboard.create_session(ttl_s=60.0)

    # Quota hook returning False
    def failing_quota_hook(sess: str, msg: UACPMessage) -> bool:
        return False

    breaker = CircuitBreaker(whiteboard=whiteboard, quota_hook=failing_quota_hook)

    msg = UACPMessage(
        sender=Party(agent_id="a"),
        recipient=Party(agent_id="b"),
        intent=Intent.heartbeat,
        payload={},
        correlation_id=session_id,
        trace_id="trace-3",
    )

    err = await breaker.check(session_id, msg, raise_error=False)
    assert err is not None
    assert err.code == JSONRPCErrorCode.QUOTA_EXCEEDED
    assert breaker.is_session_halted(session_id) is True
    assert breaker.get_halt_error(session_id) is not None

    # Check that subsequent call with raise_error=True raises JSONRPCError
    with pytest.raises(Exception) as exc_info:
        await breaker.check(session_id, msg, raise_error=True)
    assert getattr(exc_info.value, "code", None) == JSONRPCErrorCode.QUOTA_EXCEEDED

    # Quota hook raising exception
    def error_quota_hook(sess: str, msg: UACPMessage) -> bool:
        raise RuntimeError("Quota service offline")

    session_id_2 = await whiteboard.create_session(ttl_s=60.0)
    breaker_err = CircuitBreaker(whiteboard=whiteboard, quota_hook=error_quota_hook)
    err2 = await breaker_err.check(session_id_2, msg, raise_error=False)
    assert err2 is not None
    assert err2.code == JSONRPCErrorCode.QUOTA_EXCEEDED


@pytest.mark.asyncio
async def test_negotiation_policy_branches() -> None:
    """Test DefaultNegotiationPolicy constraint checks and counter proposals."""
    card = AgentCard(
        agent_id="auditor_agent",
        engine="test",
        role="auditor",
        capabilities=[
            Capability(
                name="audit_task",
                description="Performs financial audit",
                avg_latency_ms=2500,  # 2.5s
                max_input_chars=4000,
            )
        ],
    )
    context = AgentNegotiationContext(
        agent_id="auditor_agent",
        card=card,
        capabilities=["audit_task"],
    )
    policy = DefaultNegotiationPolicy(max_rounds=2)

    # 1. Capability missing
    prop_missing = NegotiatePayload(
        task="unknown_capability",
        constraints={},
        round=1,
    )
    decision1 = policy.evaluate(prop_missing, context)
    assert decision1.action == NegotiationAction.reject
    assert decision1.reason_code == "CAPABILITY_NOT_FOUND"

    # 2. Deadline too short (requested 1.0s vs 2.5s min)
    prop_short_deadline = NegotiatePayload(
        task="audit_task",
        constraints={"deadline_s": 1.0},
        round=1,
    )
    decision2 = policy.evaluate(prop_short_deadline, context)
    assert decision2.action == NegotiationAction.counter
    assert decision2.reason_code == "DEADLINE_TOO_SHORT"
    assert decision2.modified_constraints is not None
    assert decision2.modified_constraints.get("deadline_s", 0) > 1.0

    # 3. Max tokens exceeded
    prop_excessive_tokens = NegotiatePayload(
        task="audit_task",
        constraints={"max_tokens": 10000},
        round=1,
    )
    decision3 = policy.evaluate(prop_excessive_tokens, context)
    assert decision3.action == NegotiationAction.counter
    assert decision3.reason_code == "MAX_TOKENS_EXCEEDED"
    assert decision3.modified_constraints is not None
    assert decision3.modified_constraints.get("max_tokens") == 4000

    # 4. Exceeds max rounds
    prop_round_3 = NegotiatePayload(
        task="audit_task",
        constraints={},
        round=3,
    )
    decision4 = policy.evaluate(prop_round_3, context, round_num=3)
    assert decision4.action == NegotiationAction.no_agreement
    assert decision4.reason_code == "MAX_ROUNDS_REACHED"


@pytest.mark.asyncio
async def test_inproc_transport_branches() -> None:
    """Test in-process transport error responses, deregister, and error handling."""
    transport = InProcessTransport()
    msg = UACPMessage(
        sender=Party(agent_id="sender"),
        recipient=Party(agent_id="unregistered_agent"),
        intent=Intent.heartbeat,
        payload={},
        correlation_id="test-corr",
        trace_id="trace-4",
    )
    # Deliver to unregistered agent returns CAPABILITY_NOT_FOUND
    res = await transport.deliver(msg)
    assert res.error is not None
    assert res.error.code == JSONRPCErrorCode.CAPABILITY_NOT_FOUND

    # Register an agent handler that raises JSONRPCError
    async def failing_handler(req: JSONRPCRequest) -> JSONRPCResponse:
        raise JSONRPCError(code=JSONRPCErrorCode.INTERNAL_ERROR, message="Custom agent error")

    transport.register_agent("error_agent", failing_handler)
    assert transport.has_agent("error_agent") is True

    msg_error = UACPMessage(
        sender=Party(agent_id="sender"),
        recipient=Party(agent_id="error_agent"),
        intent=Intent.heartbeat,
        payload={},
        correlation_id="test-corr",
        trace_id="trace-5",
    )
    res_err = await transport.deliver(msg_error)
    assert res_err.error is not None
    assert res_err.error.code == JSONRPCErrorCode.INTERNAL_ERROR
    assert "Custom agent error" in res_err.error.message

    # Deregister agent
    removed = transport.deregister_agent("error_agent")
    assert removed is True
    assert transport.has_agent("error_agent") is False
