"""Unit tests for pure frontend helper functions (without Streamlit or live APIs)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from frontend.helpers import (
    _negotiate_with_policy_sync,
    adjust_subtask_difficulty,
    assign_subtasks_with_rules,
    build_assignment_table_rows,
    build_benchmark_chart_data,
    build_benchmark_comparison_rows,
    build_message_timeline_rows,
    build_per_agent_table,
    build_plan_table_rows,
    build_rubric_table_rows,
    build_task_metric_cards,
    estimate_live_comparison_calls,
    evaluate_circuit_breaker_status,
    format_plan_display_rows,
    get_benchmark_metadata,
    get_benchmark_verdict,
    get_example_tasks,
    get_live_mode_status,
    get_registry_agents,
    load_benchmark_bundle_safe,
    load_decision_rules,
    resolve_benchmark_results_path,
    run_single_live_comparison,
    run_task_pipeline_stages,
)

from uacp.adapters.base import AdapterCapabilities
from uacp.adapters.fake_adapter import FakeAdapter
from uacp.benchmark.metrics import BenchmarkRunMetrics, ModelTokenSummary
from uacp.benchmark.runner import BenchmarkResultsBundle, ModelMetadata
from uacp.protocol.capabilities import AgentCard, Capability, CapabilityRegistry
from uacp.protocol.negotiation import DefaultNegotiationPolicy
from uacp.runner.recorder import compute_request_hash
from uacp.scl.context import RuntimeContext, bind
from uacp.scl.parser import parse_file


def test_live_mode_status_missing_and_never_leaks_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Live mode is disabled when required env vars are absent and never exposes secrets."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    status_missing = get_live_mode_status(reload_env=False)
    assert status_missing["live_available"] is False
    assert "GEMINI_API_KEY" in status_missing["required_env_vars"]
    assert "GROQ_API_KEY" in status_missing["required_env_vars"]
    assert "GEMINI_API_KEY" in status_missing["missing_env_vars"]
    assert "GROQ_API_KEY" in status_missing["missing_env_vars"]
    assert "Live disabled" in status_missing["message"]

    secret_a = "AIzaSySENTINEL_NEVER_SHOW_123456"
    secret_b = "gsk_SENTINEL_NEVER_SHOW_654321"
    monkeypatch.setenv("GEMINI_API_KEY", secret_a)
    monkeypatch.setenv("GROQ_API_KEY", secret_b)

    status_ok = get_live_mode_status(reload_env=False)
    assert status_ok["live_available"] is True
    assert status_ok["missing_env_vars"] == []
    serialized = json.dumps(status_ok)
    assert secret_a not in serialized
    assert secret_b not in serialized


def test_load_decision_rules_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decision rules, rubric 1-5, adjustments, and limits load directly from YAML config."""
    monkeypatch.delenv("UACP_MAX_HOPS", raising=False)
    rules = load_decision_rules("config/decision_rules.yaml")
    rubric_rows = build_rubric_table_rows(rules)

    assert [r["Level"] for r in rubric_rows] == [1, 2, 3, 4, 5]
    adj_names = [a["name"] for a in rules["adjustments"]]
    assert adj_names == ["input_size", "needs_code", "has_dependencies"]
    assert rules["limits"]["max_negotiation_rounds"] == 2
    assert rules["limits"]["max_hops"] == 5

    monkeypatch.setenv("UACP_MAX_HOPS", "7")
    overridden = load_decision_rules("config/decision_rules.yaml")
    assert overridden["limits"]["max_hops"] == 7


def test_get_registry_agents_reads_config_and_load_overrides() -> None:
    """Registered agent cards include alias, model_id, strengths, level, and load."""
    agents = get_registry_agents(load_overrides={"alpha": 2, "beta": 1})
    by_id = {a["agent_id"]: a for a in agents}

    assert set(by_id.keys()) == {"alpha", "beta"}
    assert by_id["alpha"]["complexity_level"] == 5
    assert by_id["alpha"]["current_load"] == 2
    assert "audit" in by_id["alpha"]["strengths"]
    assert by_id["alpha"]["model_alias"] == "alpha_default"
    assert by_id["alpha"]["provider"] == "gemini"
    assert by_id["alpha"]["model_id"] == "gemini-3.1-flash-lite"

    assert by_id["beta"]["complexity_level"] == 3
    assert by_id["beta"]["current_load"] == 1
    assert by_id["beta"]["provider"] == "groq"
    assert by_id["beta"]["model_id"] == "openai/gpt-oss-20b"
    assert "code_generation" in by_id["beta"]["strengths"]


def test_adjust_subtask_difficulty_and_plan_table() -> None:
    """Difficulty rules apply input size, needs code, dependencies, and clamp 1..5."""
    rules = load_decision_rules("config/decision_rules.yaml")

    sub_large_audit = {
        "id": "subtask-1",
        "title": "Audit ledger",
        "description": "Inspect double-entry transactions for anomalies.",
        "complexity_score": 8,  # -> AI diff 4
        "required_capability": "financial_audit",
        "depends_on": [],
    }
    adj1 = adjust_subtask_difficulty(sub_large_audit, ledger_entries=60, rules=rules)
    assert adj1["ai_difficulty"] == 4
    assert adj1["adjusted_difficulty"] == 5
    assert any("input size" in r for r in adj1["adjustment_reasons"])

    sub_code_dep = {
        "id": "subtask-2",
        "title": "Remediation script",
        "description": "Write Python code to mitigate findings.",
        "complexity_score": 2,  # -> AI diff 1
        "required_capability": "remediation_execution",
        "depends_on": ["subtask-1"],
    }
    adj2 = adjust_subtask_difficulty(sub_code_dep, ledger_entries=60, rules=rules)
    assert adj2["ai_difficulty"] == 1
    assert adj2["adjusted_difficulty"] == 2  # +1 cap instead of +2 stack
    assert any("needs code" in r for r in adj2["adjustment_reasons"])
    assert any("has dependencies" in r for r in adj2["adjustment_reasons"])
    assert any("capped at +1" in r for r in adj2["adjustment_reasons"])

    # Coding subtask with AI difficulty 2 + dependencies stays <= 3 (fits Beta Level 3)
    sub_code_ai2_dep = {
        "id": "subtask-2b",
        "title": "Cursor helper and pytest tests",
        "description": "Write Python cursor helper with unit tests.",
        "complexity_score": 4,  # -> AI diff 2
        "required_capability": "code_generation",
        "depends_on": ["subtask-1"],
    }
    adj2b = adjust_subtask_difficulty(sub_code_ai2_dep, ledger_entries=60, rules=rules)
    assert adj2b["ai_difficulty"] == 2
    assert adj2b["adjusted_difficulty"] == 3
    assert adj2b["needs_code"] is True

    # code_generation primary strength does not get double-penalized for needing code
    sub_code_primary = {
        "id": "subtask-2c",
        "title": "Implement helper module",
        "description": "Write Python helper code.",
        "complexity_score": 6,  # -> AI diff 3
        "required_capability": "code_generation",
        "depends_on": [],
    }
    adj2c = adjust_subtask_difficulty(sub_code_primary, rules=rules)
    assert adj2c["ai_difficulty"] == 3
    assert adj2c["adjusted_difficulty"] == 3
    assert adj2c["needs_code"] is True

    # Clamping check at maximum 5
    sub_cap = {
        "id": "subtask-3",
        "title": "Verify Python script",
        "description": "Audit complex patch.",
        "complexity_score": 10,  # -> AI diff 5
        "required_capability": "financial_audit",
        "depends_on": ["subtask-2"],
    }
    adj3 = adjust_subtask_difficulty(sub_cap, ledger_entries=100, rules=rules)
    assert adj3["adjusted_difficulty"] == 5

    plan = {
        "task_summary": "Audit and fix",
        "subtasks": [sub_large_audit, sub_code_dep],
    }
    raw_rows = build_plan_table_rows(plan, ledger_entries=60, rules=rules)
    display_rows = format_plan_display_rows(raw_rows)
    assert len(display_rows) == 2
    assert "_needs_code" not in display_rows[0]
    assert display_rows[0]["AI Difficulty"] == 4
    assert display_rows[0]["Adjusted Difficulty"] == 5
    assert display_rows[1]["Adjusted Difficulty"] == 2


def test_assign_subtasks_covers_why_and_all_rejection_reasons() -> None:
    """Assignment covers level too low, load too high, rejected, no agreement, and Why text."""
    rules = load_decision_rules("config/decision_rules.yaml")
    models_map = {
        "alpha_alias": {"provider": "gemini", "model_id": "test-strong"},
        "beta_alias": {"provider": "groq", "model_id": "test-fast"},
        "busy_alias": {"provider": "groq", "model_id": "test-busy"},
        "mismatch_alias": {"provider": "ollama", "model_id": "test-mismatch"},
    }
    aliases = {
        "alpha": "alpha_alias",
        "beta": "beta_alias",
        "busy": "busy_alias",
        "mismatch": "mismatch_alias",
    }

    reg = CapabilityRegistry()
    reg.register(
        AgentCard(
            agent_id="alpha",
            engine="gemini",
            capabilities=[
                Capability(
                    name="audit",
                    complexity_level=5,
                    strengths=["audit", "analysis"],
                    cost_hint=0.5,
                )
            ],
            current_load=0,
        )
    )
    reg.register(
        AgentCard(
            agent_id="beta",
            engine="groq",
            capabilities=[
                Capability(
                    name="code",
                    complexity_level=3,
                    strengths=["code_generation"],
                    cost_hint=0.1,
                )
            ],
            current_load=0,
        )
    )
    reg.register(
        AgentCard(
            agent_id="busy",
            engine="groq",
            capabilities=[
                Capability(
                    name="audit",
                    complexity_level=5,
                    strengths=["audit"],
                    cost_hint=0.1,
                )
            ],
            current_load=5,  # >= max_agent_load (5)
        )
    )
    reg.register(
        AgentCard(
            agent_id="mismatch",
            engine="ollama",
            capabilities=[
                Capability(
                    name="writing",
                    complexity_level=5,
                    strengths=["writing"],
                    cost_hint=0.0,
                )
            ],
            current_load=0,
        )
    )

    plan_rows = [
        {
            "Subtask ID": "sub-1",
            "Title": "Deep forensic audit",
            "Description": "Audit complex ledger anomalies",
            "Adjusted Difficulty": 4,
            "Required Capability": "audit",
            "_needs_code": False,
            "_estimated_tokens": 1000,
        }
    ]
    assigned = assign_subtasks_with_rules(
        plan_rows=plan_rows,
        registry=reg,
        agent_aliases=aliases,
        models_map=models_map,
        rules=rules,
    )
    assert len(assigned) == 1
    first = assigned[0]
    assert first["chosen_agent"] == "alpha"
    assert "difficulty 4 is within level 5" in first["why"]
    assert "strengths match audit" in first["why"]
    assert "load 0" in first["why"]
    assert "accepted in 1 round" in first["why"]
    assert "beta: level too low" in first["other_candidates"]
    assert "busy: load too high" in first["other_candidates"]
    assert "mismatch: rejected" in first["other_candidates"]

    table_rows = build_assignment_table_rows(assigned)
    assert table_rows[0]["Model"] == "alpha_alias (test-strong)"

    # Explicit no_agreement case: policy limits max_rounds=1 while agent load triggers counter
    no_agree_reg = CapabilityRegistry()
    no_agree_reg.register(
        AgentCard(
            agent_id="overloaded",
            engine="groq",
            capabilities=[
                Capability(
                    name="code",
                    complexity_level=5,
                    strengths=["code_generation"],
                )
            ],
            current_load=4,
        )
    )
    strict_rules = {
        "limits": {
            "max_negotiation_rounds": 1,
            "max_hops": 5,
            "max_agent_load": 4,  # triggers counter inside DefaultNegotiationPolicy if <= eval
        }
    }
    # Force policy evaluation path by keeping initial_loads below pre-check via custom rules:
    # Here pre-check catches >=4 -> load too high; verify unassigned & reason recorded cleanly.
    unassigned = assign_subtasks_with_rules(
        plan_rows=[
            {
                "Subtask ID": "sub-2",
                "Title": "Code fix",
                "Description": "Write python patch",
                "Adjusted Difficulty": 3,
                "Required Capability": "code",
                "_needs_code": True,
                "_estimated_tokens": 500,
            }
        ],
        registry=no_agree_reg,
        agent_aliases={"overloaded": "beta_alias"},
        models_map=models_map,
        rules=strict_rules,
    )
    assert unassigned[0]["assigned"] is False
    assert unassigned[0]["chosen_agent"] == "Unassigned"
    assert "load too high" in unassigned[0]["other_candidates"]

    # Also test genuine policy no_agreement when pre-filter passes but DefaultNegotiationPolicy
    # receives a round-1 counter that cannot settle within max_rounds=1
    counter_rules = {
        "limits": {
            "max_negotiation_rounds": 1,
            "max_hops": 5,
            "max_agent_load": 5,
        }
    }
    # Load=4 < 5 passes pre-filter? Wait: DefaultNegotiationPolicy uses same max_load=5.
    # Level gap = 1 cannot pass pre-filter unless tested directly via _negotiate_with_policy_sync
    # or custom card load=4 vs policy max_load=4. Verify _negotiate_with_policy_sync directly!
    card_one_below = AgentCard(
        agent_id="beta",
        engine="groq",
        capabilities=[Capability(name="code", complexity_level=3, strengths=["code_generation"])],
        current_load=0,
    )
    ok, rounds_used, code, reason = _negotiate_with_policy_sync(
        subtask_id="sub-x",
        subtask_text="Complex code task",
        adjusted_difficulty=4,
        required_strengths=["code_generation"],
        candidate={
            "agent_id": "beta",
            "card": card_one_below,
            "level": 3,
            "strengths": ["code_generation"],
            "load": 0,
        },
        policy=DefaultNegotiationPolicy(max_load=5, max_rounds=1),
        max_rounds=1,
        estimated_tokens=500,
    )
    assert ok is False
    assert code == "MAX_ROUNDS_REACHED"
    assert "no agreement" in reason
    assert rounds_used == 1
    assert counter_rules["limits"]["max_negotiation_rounds"] == 1


def test_halted_session_timeline_cards_and_per_agent_table() -> None:
    """A halted session marks breaker red, preserves halt reason, and builds metric cards."""
    halted_events = [
        {
            "event_type": "message.delivered",
            "data": {
                "hop": 1,
                "sender": "coordinator",
                "recipient": "alpha",
                "intent": "negotiate",
            },
        },
        {
            "event_type": "message.delivered",
            "data": {
                "hop": 2,
                "sender": "alpha",
                "recipient": "beta",
                "intent": "task_delegation",
            },
        },
        {
            "event_type": "message.delivered",
            "data": {
                "hop": 3,
                "sender": "beta",
                "recipient": "alpha",
                "intent": "task_delegation",
            },
        },
        {
            "event_type": "message.delivered",
            "data": {
                "hop": 4,
                "sender": "alpha",
                "recipient": "beta",
                "intent": "task_delegation",
            },
        },
        {
            "event_type": "message.delivered",
            "data": {
                "hop": 5,
                "sender": "beta",
                "recipient": "alpha",
                "intent": "task_delegation",
            },
        },
        {
            "event_type": "session.halted",
            "data": {
                "reason": "HopLimitExceeded: authoritative hop 5 reached or exceeded max_hops 5",
                "code": -32001,
            },
        },
    ]
    breaker = evaluate_circuit_breaker_status(halted_events, max_hops=5)
    assert breaker["tripped"] is True
    assert breaker["color"] == "red"
    assert breaker["current_hop"] == 5
    assert "HopLimitExceeded" in str(breaker["halt_reason"])

    timeline = build_message_timeline_rows(halted_events)
    assert len(timeline) == 6
    assert timeline[-1]["Hop"] == "HALT"
    assert "session.halted" in timeline[-1]["Intent"]

    calls = [
        {
            "agent_id": "alpha",
            "alias": "alpha_default",
            "model_id": "model-a",
            "intent": "task_planning",
            "total_tokens": 500,
            "duration_s": 0.4,
        },
        {
            "agent_id": "beta",
            "alias": "beta_default",
            "model_id": "model-b",
            "intent": "exec_subtask-2",
            "total_tokens": 250,
            "duration_s": 0.2,
        },
    ]
    sub_results = [
        {"subtask_id": "subtask-1", "executor": "alpha", "execution_time_s": 0.3},
        {"subtask_id": "subtask-2", "executor": "beta", "execution_time_s": 0.6},
    ]
    cards = build_task_metric_cards(
        wall_time_s=1.35,
        calls=calls,
        repairs=1,
        breaker_status=breaker,
    )
    assert cards["total_time_s"] == 1.35
    assert cards["total_tokens"] == 750
    assert cards["llm_calls"] == 2
    assert cards["repairs"] == 1
    assert cards["hops"] == 5
    assert cards["halted"] is True

    per_agent = build_per_agent_table(
        calls=calls,
        subtask_results=sub_results,
        agent_aliases={"alpha": "alpha_default", "beta": "beta_default"},
        models_map={
            "alpha_default": {"model_id": "model-a"},
            "beta_default": {"model_id": "model-b"},
        },
    )
    by_agent = {r["Agent"]: r for r in per_agent}
    assert by_agent["alpha"]["Tokens"] == 500
    assert by_agent["alpha"]["Subtasks Handled"] == 1
    assert by_agent["alpha"]["Time (s)"] == 0.7  # 0.3 subtask + 0.4 planning
    assert by_agent["beta"]["Time (s)"] == 0.6  # includes sandbox/subtask work


def test_benchmark_worse_multi_agent_comparison_and_verdict() -> None:
    """Hand-made bundle where multi-agent is worse reports negative deltas honestly."""
    bundle = BenchmarkResultsBundle(
        timestamp_utc="2026-12-05T12:00:00+00:00",
        is_dry_run=False,
        sizes=["small"],
        repeats=2,
        single_alias="alpha_default",
        alpha_alias="alpha_default",
        beta_alias="beta_default",
        models={
            "alpha_default": ModelMetadata(
                alias="alpha_default", provider="gemini", model_id="model-a"
            ),
            "beta_default": ModelMetadata(
                alias="beta_default", provider="groq", model_id="model-b"
            ),
        },
        runs=[
            BenchmarkRunMetrics(
                size="small",
                repeat=1,
                seed=42,
                system="single_agent",
                wall_time_s=1.0,
                active_time_s=1.0,
                total_tokens=1000,
                strong_model_tokens=1000,
                llm_calls=1,
                schema_ok=True,
                f1=1.0,
                fix_rate=1.0,
                per_model_tokens={
                    "alpha_default": ModelTokenSummary(
                        alias="alpha_default", total_tokens=1000, llm_calls=1
                    )
                },
            ),
            BenchmarkRunMetrics(
                size="small",
                repeat=2,
                seed=43,
                system="single_agent",
                wall_time_s=1.4,
                active_time_s=1.4,
                total_tokens=1200,
                strong_model_tokens=1200,
                llm_calls=1,
                schema_ok=True,
                f1=1.0,
                fix_rate=1.0,
            ),
            BenchmarkRunMetrics(
                size="small",
                repeat=1,
                seed=42,
                system="multi_agent",
                wall_time_s=2.5,
                active_time_s=2.5,
                total_tokens=2000,
                strong_model_tokens=1400,
                llm_calls=4,
                schema_ok=True,
                f1=0.75,
                fix_rate=0.5,
                hops=4,
                subtask_count=2,
            ),
            BenchmarkRunMetrics(
                size="small",
                repeat=2,
                seed=43,
                system="multi_agent",
                wall_time_s=3.5,
                active_time_s=3.5,
                total_tokens=2400,
                strong_model_tokens=1900,
                llm_calls=5,
                schema_ok=False,
                f1=0.75,
                fix_rate=0.5,
                hops=4,
                subtask_count=2,
            ),
        ],
    )

    rows = build_benchmark_comparison_rows(bundle, "small")
    by_metric = {r["Metric"]: r for r in rows}
    assert by_metric["Active Time (s)"]["Single-Agent"] == "1.200s (1.000 to 1.400)"
    # Completed-run-only aggregation excludes repeat 2 (schema_ok=False, 3.5s)
    assert by_metric["Active Time (s)"]["Multi-Agent"] == "2.500s (2.500 to 2.500)"
    assert by_metric["Total Tokens"]["Multi-Agent"] == "2,000.0 (2,000 to 2,000)"
    assert by_metric["Estimated Cost (USD / 1k runs)"]["Single-Agent"] == "N/A"
    assert by_metric["Fast-Model Offload (%)"]["Single-Agent"] == "0.0% (0.0% to 0.0%)"
    assert by_metric["Fast-Model Offload (%)"]["Multi-Agent"] == "30.0% (30.0% to 30.0%)"
    assert by_metric["Schema Pass Rate"]["Single-Agent"] == "100.0% (2/2)"
    assert by_metric["Schema Pass Rate"]["Multi-Agent"] == "50.0% (1/2)"
    assert by_metric["Detection F1"]["Multi-Agent"] == "0.750 (0.750 to 0.750) (completed: 0.750)"

    charts = build_benchmark_chart_data(bundle, "small")
    assert set(charts.keys()) == {"active_time_s", "total_tokens", "strong_model_tokens", "f1"}
    assert charts["f1"][0]["Anomaly Detection F1 Score"] == 1.0
    assert charts["f1"][1]["Anomaly Detection F1 Score"] == 0.75

    verdict = get_benchmark_verdict(bundle)
    assert "Worse on:" in verdict["markdown"]
    assert "total_tokens" in verdict["markdown"]
    assert "strong_model_tokens" in verdict["markdown"]
    assert "F1" in verdict["markdown"]
    assert "fix_rate" in verdict["markdown"]
    assert "active_time_s" in verdict["markdown"]
    assert "schema_ok" in verdict["markdown"]


def test_benchmark_cost_chart_included_when_pricing_known() -> None:
    """Equivalent compute cost row and chart appear when config pricing matches model_ids."""
    from uacp.benchmark.runner import load_benchmark_config

    cfg = load_benchmark_config("config/benchmark.yaml")
    model_ids = [k for k in cfg.reference_pricing_per_1m_usd if k != "default"]
    strong_id, fast_id = model_ids[0], model_ids[-1]

    bundle = BenchmarkResultsBundle(
        timestamp_utc="2026-12-05T12:00:00+00:00",
        is_dry_run=False,
        sizes=["small"],
        repeats=1,
        single_alias="alpha_default",
        alpha_alias="alpha_default",
        beta_alias="beta_default",
        planner_alias="beta_default",
        runs=[
            BenchmarkRunMetrics(
                size="small",
                repeat=1,
                seed=42,
                system="single_agent",
                active_time_s=10.0,
                total_tokens=2000,
                strong_model_alias="alpha_default",
                strong_model_tokens=2000,
                schema_ok=True,
                per_model_tokens={
                    "alpha_default": ModelTokenSummary(
                        alias="alpha_default",
                        model_id=strong_id,
                        input_tokens=1000,
                        output_tokens=1000,
                        total_tokens=2000,
                        llm_calls=1,
                    )
                },
            ),
            BenchmarkRunMetrics(
                size="small",
                repeat=1,
                seed=42,
                system="multi_agent",
                active_time_s=20.0,
                total_tokens=3000,
                strong_model_alias="alpha_default",
                strong_model_tokens=1000,
                schema_ok=True,
                per_model_tokens={
                    "alpha_default": ModelTokenSummary(
                        alias="alpha_default",
                        model_id=strong_id,
                        input_tokens=500,
                        output_tokens=500,
                        total_tokens=1000,
                        llm_calls=1,
                    ),
                    "beta_default": ModelTokenSummary(
                        alias="beta_default",
                        model_id=fast_id,
                        input_tokens=1000,
                        output_tokens=1000,
                        total_tokens=2000,
                        llm_calls=2,
                    ),
                },
            ),
        ],
    )
    rows = {r["Metric"]: r for r in build_benchmark_comparison_rows(bundle, "small")}
    assert rows["Estimated Cost (USD / 1k runs)"]["Single-Agent"].startswith("$")
    assert rows["Estimated Cost (USD / 1k runs)"]["Multi-Agent"].startswith("$")
    charts = build_benchmark_chart_data(bundle, "small")
    assert "estimated_cost_usd" in charts
    assert len(charts["estimated_cost_usd"]) == 2


def test_benchmark_missing_file_and_dry_run_metadata(tmp_path: Path) -> None:
    """Missing results and dry-run markers are handled cleanly without tracebacks."""
    missing = resolve_benchmark_results_path(tmp_path / "does_not_exist")
    assert missing["found"] is False
    assert "No benchmark" in str(missing["error"]) or "not found" in str(missing["error"])

    bundle, err = load_benchmark_bundle_safe(tmp_path / "missing.json")
    assert bundle is None
    assert err is not None

    dry_bundle = BenchmarkResultsBundle(
        timestamp_utc="2026-12-05T06:12:37+00:00",
        is_dry_run=True,
        banner="DRY RUN - NOT REAL RESULTS",
        sizes=["small"],
        repeats=1,
        single_alias="alpha_default",
        alpha_alias="alpha_default",
        beta_alias="beta_default",
        runs=[],
    )
    meta = get_benchmark_metadata(dry_bundle, "results/DRYRUN_benchmark_results.json")
    assert meta["is_dry_run"] is True
    assert meta["banner"] == "DRY RUN - NOT REAL RESULTS"


@pytest.mark.asyncio
async def test_replay_pipeline_offline_and_missing_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replay pipeline runs offline from recorded JSON and handles missing files safely."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    examples = get_example_tasks()
    assert set(examples.keys()) == {"ledger_audit", "mixed_text", "simple_single"}

    # Missing replay file yields clean error dict, no exception
    missing_res = await run_task_pipeline_stages(
        task_description=examples["simple_single"]["description"],
        mode="replay",
        task_key="simple_single",
        replay_file=tmp_path / "absent.json",
    )
    assert missing_res["ok"] is False
    assert "not found" in missing_res["error"].lower()

    # Build a minimal self-contained replay fixture for simple_single in tmp_path
    simple_task = examples["simple_single"]["description"]
    simple_plan = {
        "task_summary": "Simple single-subtask summary.",
        "subtasks": [
            {
                "id": "subtask-1",
                "title": "Summarize Invariant",
                "description": "Summarize double-entry equality.",
                "complexity_score": 2,
                "complexity_tier": "low",
                "required_capability": "remediation_execution",
                "estimated_tokens": 200,
                "depends_on": [],
                "proposed_assignee": "beta",
            }
        ],
    }
    worker_reply = {
        "subtask_id": "subtask-1",
        "status": "completed",
        "output": "Debits must equal credits so the accounting equation stays balanced.",
        "confidence": 0.99,
        "notes": "Completed offline.",
    }

    caps = AdapterCapabilities(supports_native_schema=True, supports_system_role=True)
    dummy = FakeAdapter(name="fake", model_id="fake-echo-v1", capabilities=caps)

    planner_doc = parse_file("examples/task_planner.scl")
    planner_bound = bind(
        planner_doc,
        RuntimeContext(
            {
                "data": {
                    "task_description": simple_task,
                    "agent_cards": [
                        {
                            "agent_id": "alpha",
                            "role": "Deep Reasoning & Forensic Financial Auditor",
                            "capabilities": ["financial_audit"],
                        },
                        {
                            "agent_id": "beta",
                            "role": "Fast Remediation Engineer & Sandbox Executor",
                            "capabilities": ["remediation_execution"],
                        },
                    ],
                }
            }
        ),
    )
    plan_compiled = dummy.compile(
        planner_bound, f"Decompose the following task: {simple_task}"
    )
    plan_hash = compute_request_hash(plan_compiled)

    worker_doc = parse_file("examples/task_worker.scl")
    worker_bound = bind(
        worker_doc,
        RuntimeContext(
            {
                "data": {
                    "subtask": simple_plan["subtasks"][0],
                    "dependency_outputs": {},
                }
            }
        ),
    )
    worker_compiled = dummy.compile(
        worker_bound,
        "Execute subtask: Summarize Invariant\nSummarize double-entry equality.",
    )
    worker_hash = compute_request_hash(worker_compiled)

    fixture_path = tmp_path / "replay.json"
    fixture_path.write_text(
        json.dumps(
            {
                "version": "1.0",
                "records": [
                    {
                        "scenario": "simple_single",
                        "alias": "beta_default",
                        "provider": "fake",
                        "model": "fake-echo-v1",
                        "request_hash": plan_hash,
                        "reply": {
                            "text": json.dumps(simple_plan),
                            "parsed": simple_plan,
                            "usage": {"input_tokens": 100, "output_tokens": 50, "requests": 1},
                        },
                    },
                    {
                        "scenario": "simple_single",
                        "alias": "beta_default",
                        "provider": "fake",
                        "model": "fake-echo-v1",
                        "request_hash": worker_hash,
                        "reply": {
                            "text": json.dumps(worker_reply),
                            "parsed": worker_reply,
                            "usage": {"input_tokens": 80, "output_tokens": 30, "requests": 1},
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    stages_seen: list[tuple[str, str]] = []
    res = await run_task_pipeline_stages(
        task_description=simple_task,
        mode="replay",
        task_key="simple_single",
        replay_file=fixture_path,
        on_stage=lambda s, st, _p: stages_seen.append((s, st)),
    )
    assert res["ok"] is True
    assert ("Plan", "complete") in stages_seen
    assert ("Assign", "complete") in stages_seen
    assert ("Execute", "complete") in stages_seen
    assert ("Merge", "complete") in stages_seen
    assert len(res["plan_rows"]) == 1
    assert res["assignment_rows"][0]["Chosen Agent"] == "beta"
    assert res["metric_cards"]["total_tokens"] == 260
    assert res["metric_cards"]["llm_calls"] == 2
    assert res["breaker_status"]["tripped"] is False


@pytest.mark.asyncio
async def test_recorded_tech_presets_offline_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """All 3 software-engineering presets are valid and replay accurately offline."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    examples = get_example_tasks()
    assert list(examples.keys()) == ["ledger_audit", "mixed_text", "simple_single"]

    p1 = examples["ledger_audit"]
    assert p1["label"] == "Data Pipeline Bug Audit & Auto-Patch (with dataset size)"
    assert p1["has_ledger"] is True
    assert p1["size_options"] == ["small", "medium", "large"]
    assert "payment event dataset" in p1["description"]

    p2 = examples["mixed_text"]
    assert p2["label"] == "Bug Diagnosis + Python Fix & Unit Tests (mixed difficulty)"
    assert p2["has_ledger"] is False
    assert p2["size_options"] == []
    assert "paginated API response cache" in p2["description"]

    p3 = examples["simple_single"]
    assert p3["label"] == "Python Input Validator Utility (simple single-subtask)"
    assert p3["has_ledger"] is False
    assert p3["size_options"] == []
    assert "validate an email format" in p3["description"]

    # Preset 1: structured dataset + sandbox verification
    res1 = await run_task_pipeline_stages(
        task_description=p1["description"],
        mode="replay",
        task_key="ledger_audit",
        dataset_size="small",
    )
    assert res1["ok"] is True
    assert res1["error"] is None
    assert len(res1["plan_rows"]) == 2
    assert res1["assignment_rows"][0]["Chosen Agent"] == "alpha"
    assert res1["assignment_rows"][1]["Chosen Agent"] == "beta"
    assert res1["final_report"]["verification"]["passed"] is True
    assert "Verification:** passed=True" in res1["merged_output"]

    # Preset 2: mixed difficulty splits high-complexity analysis -> alpha, code/tests -> beta
    res2 = await run_task_pipeline_stages(
        task_description=p2["description"],
        mode="replay",
        task_key="mixed_text",
    )
    assert res2["ok"] is True
    assert res2["error"] is None
    assert len(res2["plan_rows"]) == 2
    assert res2["plan_rows"][0]["Title"] == "Pagination Cache Bug Root-Cause Analysis"
    assert res2["plan_rows"][0]["Adjusted Difficulty"] == 4
    assert res2["plan_rows"][1]["Title"] == "Cursor-Pagination Helper & Pytest Suite"
    assert res2["plan_rows"][1]["Adjusted Difficulty"] in (2, 3)
    assert "subtask-1" in res2["plan_rows"][1]["Dependencies"]
    assert res2["assignment_rows"][0]["Chosen Agent"] == "alpha"
    assert "level 3 < difficulty 4" in res2["assignment_rows"][0]["Other Candidates Considered"]
    assert res2["assignment_rows"][1]["Chosen Agent"] == "beta"

    # Preset 3: single simple subtask runs exclusively on beta with 0 alpha calls/tokens
    res3 = await run_task_pipeline_stages(
        task_description=p3["description"],
        mode="replay",
        task_key="simple_single",
    )
    assert res3["ok"] is True
    assert res3["error"] is None
    assert len(res3["plan_rows"]) == 1
    assert res3["plan_rows"][0]["Title"] == "Email & Password Input Validator + Tests"
    assert res3["plan_rows"][0]["Adjusted Difficulty"] == 2
    assert res3["assignment_rows"][0]["Chosen Agent"] == "beta"
    by_agent3 = {r["Agent"]: r for r in res3["per_agent_rows"]}
    assert by_agent3["alpha"]["Subtasks Handled"] == 0
    assert by_agent3["alpha"]["LLM Calls"] == 0
    assert by_agent3["alpha"]["Tokens"] == 0
    assert by_agent3["beta"]["Subtasks Handled"] == 1
    assert by_agent3["beta"]["LLM Calls"] >= 1
    assert by_agent3["beta"]["Tokens"] > 0


def test_coding_ai2_assigns_to_beta_and_diff5_escalates_to_alpha() -> None:
    """AI difficulty 2 coding + deps fits Beta; difficulty 5 coding escalates to Alpha."""
    from frontend.helpers import get_model_metadata_map

    from uacp.runner.task_division_runner import default_task_division_registry

    rules = load_decision_rules("config/decision_rules.yaml")
    models_map = get_model_metadata_map("config/models.yaml")
    registry, aliases = default_task_division_registry()

    plan = {
        "task_summary": "Mixed coding and high-difficulty patch",
        "subtasks": [
            {
                "id": "subtask-1",
                "title": "Implement helper with dependencies",
                "description": "Write Python cursor pagination helper and pytest tests.",
                "complexity_score": 4,  # AI diff 2 -> Adjusted diff 3 (<= Beta level 3)
                "required_capability": "code_generation",
                "depends_on": ["subtask-0"],
                "estimated_tokens": 500,
            },
            {
                "id": "subtask-2",
                "title": "Complex distributed transaction patch",
                "description": "Write Python consensus state recovery patch.",
                "complexity_score": 10,  # AI diff 5 -> Adjusted diff 5 (> Beta level 3)
                "required_capability": "code_generation",
                "depends_on": [],
                "estimated_tokens": 1000,
            },
        ],
    }

    plan_rows = build_plan_table_rows(plan, rules=rules)
    assert plan_rows[0]["AI Difficulty"] == 2
    assert plan_rows[0]["Adjusted Difficulty"] == 3
    assert plan_rows[1]["Adjusted Difficulty"] == 5

    assigned = assign_subtasks_with_rules(
        plan_rows=plan_rows,
        registry=registry,
        agent_aliases=aliases,
        models_map=models_map,
        rules=rules,
    )
    assert assigned[0]["assigned"] is True
    assert assigned[0]["chosen_agent"] == "beta"
    assert assigned[0]["escalated"] is False

    assert assigned[1]["assigned"] is True
    assert assigned[1]["chosen_agent"] == "alpha"
    assert assigned[1]["escalated"] is True
    assert "escalated to alpha (level 5)" in assigned[1]["why"]
    assert "exceeded specialist beta's level 3" in assigned[1]["why"]
    assert "beta: level too low" in assigned[1]["other_candidates"]


@pytest.mark.asyncio
async def test_three_subtask_plan_completes_under_default_max_hops_and_halts_at_5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 3-subtask plan completes under default max_hops=10 and halts when max_hops=5."""
    from frontend.helpers import get_task_division_max_hops

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("UACP_MAX_HOPS", raising=False)

    assert get_task_division_max_hops() == 10

    task_desc = "Diagnose race condition, implement fix, and write integration verification."
    plan_3 = {
        "task_summary": "Three-phase bug fix pipeline",
        "subtasks": [
            {
                "id": "subtask-1",
                "title": "Root-Cause Diagnosis",
                "description": "Analyze concurrency race condition.",
                "complexity_score": 8,
                "complexity_tier": "high",
                "required_capability": "analysis",
                "estimated_tokens": 800,
                "depends_on": [],
                "proposed_assignee": "alpha",
            },
            {
                "id": "subtask-2",
                "title": "Implement Python Fix",
                "description": "Write Python lock guard helper.",
                "complexity_score": 2,
                "complexity_tier": "low",
                "required_capability": "code_generation",
                "estimated_tokens": 500,
                "depends_on": ["subtask-1"],
                "proposed_assignee": "beta",
            },
            {
                "id": "subtask-3",
                "title": "Add Unit Tests",
                "description": "Write pytest concurrency test cases.",
                "complexity_score": 2,
                "complexity_tier": "low",
                "required_capability": "code_generation",
                "estimated_tokens": 400,
                "depends_on": ["subtask-2"],
                "proposed_assignee": "beta",
            },
        ],
    }
    caps = AdapterCapabilities(supports_native_schema=True, supports_system_role=True)
    dummy = FakeAdapter(name="fake", model_id="fake-echo-v1", capabilities=caps)
    planner_doc = parse_file("examples/task_planner.scl")
    planner_bound = bind(
        planner_doc,
        RuntimeContext(
            {
                "data": {
                    "task_description": task_desc,
                    "agent_cards": [
                        {
                            "agent_id": "alpha",
                            "role": "Deep Reasoning & Forensic Financial Auditor",
                            "capabilities": ["financial_audit"],
                        },
                        {
                            "agent_id": "beta",
                            "role": "Fast Remediation Engineer & Sandbox Executor",
                            "capabilities": ["remediation_execution"],
                        },
                    ],
                }
            }
        ),
    )
    plan_hash = compute_request_hash(
        dummy.compile(planner_bound, f"Decompose the following task: {task_desc}")
    )

    worker_doc = parse_file("examples/task_worker.scl")
    records = [
        {
            "scenario": "mixed_text",
            "alias": "beta_default",
            "provider": "fake",
            "model": "fake-echo-v1",
            "request_hash": plan_hash,
            "reply": {
                "text": json.dumps(plan_3),
                "parsed": plan_3,
                "usage": {"input_tokens": 120, "output_tokens": 90, "requests": 1},
            },
        }
    ]
    prev_out = ""
    for st in plan_3["subtasks"]:
        deps = {"subtask-1": prev_out} if st["id"] == "subtask-2" else (
            {"subtask-2": prev_out} if st["id"] == "subtask-3" else {}
        )
        w_bound = bind(
            worker_doc,
            RuntimeContext({"data": {"subtask": st, "dependency_outputs": deps}}),
        )
        w_hash = compute_request_hash(
            dummy.compile(w_bound, f"Execute subtask: {st['title']}\n{st['description']}")
        )
        out_text = f"Completed {st['id']}"
        prev_out = out_text
        w_reply = {
            "subtask_id": st["id"],
            "status": "completed",
            "output": out_text,
            "confidence": 0.95,
            "notes": "ok",
        }
        records.append(
            {
                "scenario": "mixed_text",
                "alias": "alpha_default" if st["id"] == "subtask-1" else "beta_default",
                "provider": "fake",
                "model": "fake-echo-v1",
                "request_hash": w_hash,
                "reply": {
                    "text": json.dumps(w_reply),
                    "parsed": w_reply,
                    "usage": {"input_tokens": 60, "output_tokens": 40, "requests": 1},
                },
            }
        )

    fixture_path = tmp_path / "three_sub.json"
    fixture_path.write_text(json.dumps({"version": "1.0", "records": records}), encoding="utf-8")

    # 1. Default max_hops=10 completes all 3 subtasks cleanly (6 protocol hops)
    res_ok = await run_task_pipeline_stages(
        task_description=task_desc,
        mode="replay",
        task_key="mixed_text",
        replay_file=fixture_path,
    )
    assert res_ok["ok"] is True
    assert res_ok["error"] is None
    assert res_ok["breaker_status"]["tripped"] is False
    assert res_ok["breaker_status"]["max_hops"] == 10
    assert res_ok["metric_cards"]["hops"] == 6
    assert len(res_ok["subtask_results"]) == 3

    # 2. Explicit max_hops=5 still trips circuit breaker cleanly
    res_halt = await run_task_pipeline_stages(
        task_description=task_desc,
        mode="replay",
        task_key="mixed_text",
        replay_file=fixture_path,
        max_hops=5,
    )
    assert res_halt["ok"] is True
    assert res_halt["breaker_status"]["tripped"] is True
    assert res_halt["breaker_status"]["max_hops"] == 5
    assert "HopLimitExceeded" in str(res_halt["error"])


@pytest.mark.asyncio
async def test_live_comparison_estimate_and_missing_keys_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live comparison estimates max calls and refuses safely when keys are missing."""
    est_ledger = estimate_live_comparison_calls(task_key="ledger_audit", dataset_size="small")
    assert est_ledger["is_ledger"] is True
    assert est_ledger["max_calls"] > est_ledger["expected_calls"]

    est_text = estimate_live_comparison_calls(
        task_key="mixed_text", task_description="Analyze risk summary."
    )
    assert est_text["is_ledger"] is False
    assert est_text["max_calls"] > 0

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    res = await run_single_live_comparison(
        task_description="Test task",
        task_key="simple_single",
        reload_env=False,
    )
    assert res["ok"] is False
    assert "missing" in res["error"].lower() or "disabled" in res["error"].lower()


def test_legacy_helpers_still_functional(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserved SCL playground and trace helpers remain compatible."""
    from frontend.helpers import (
        compile_for_providers,
        detect_environment_mode,
        format_metrics_summary,
        format_trace_timeline,
        format_whiteboard_state,
        parse_and_validate_scl,
    )

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert detect_environment_mode() == "replay"

    scl_src = Path("examples/task_worker.scl").read_text(encoding="utf-8")
    parsed = parse_and_validate_scl(scl_src)
    assert parsed["valid"] is True

    compiled = compile_for_providers(
        scl_src,
        {"subtask": {"id": "s1"}, "dependency_outputs": {}},
    )
    assert compiled["error"] is None
    assert compiled["gemini"] is not None
    assert compiled["openai_compat"] is not None
    assert compiled["ollama"] is not None

    wb_fmt = format_whiteboard_state({"k1": {"version": 2, "author": "alpha", "value": [1]}})
    assert wb_fmt["k1"]["version"] == 2
    tl = format_trace_timeline(
        [{"event_type": "message.delivered", "data": {"hop": 1, "sender": "a", "recipient": "b"}}]
    )
    assert tl[0]["hop"] == 1
    ms = format_metrics_summary({"alpha_precision": 1.0, "total_hops": 3})
    assert ms["alpha_precision"] == 1.0


def test_ui_stage_status_and_agent_card_helpers() -> None:
    """Stage status cards and sidebar agent cards use semantic colors and escape HTML."""
    from frontend.helpers import (
        build_stage_detail_text,
        get_stage_status_style,
        render_agent_card_html,
        render_stage_status_html,
    )

    assert get_stage_status_style("waiting")["color"] == "#64748B"
    assert get_stage_status_style("running")["color"] == "#2563EB"
    assert get_stage_status_style("complete")["color"] == "#059669"
    assert get_stage_status_style("failed")["color"] == "#DC2626"
    assert get_stage_status_style("halted")["color"] == "#DC2626"

    assert (
        build_stage_detail_text("Plan", "complete", [{"id": 1}, {"id": 2}])
        == "2 subtasks planned"
    )
    assert build_stage_detail_text("Assign", "complete", [{"id": 1}]) == "1 assignment negotiated"
    assert build_stage_detail_text("Merge", "complete", {}) == "Merged output and metrics ready"

    stage_html = render_stage_status_html("Plan", "running", "Working <fast>")
    assert "#2563EB" in stage_html
    assert "Running" in stage_html
    assert "Working &lt;fast&gt;" in stage_html
    assert "<fast>" not in stage_html

    card_html = render_agent_card_html(
        {
            "agent_id": "beta",
            "model_alias": "beta_default",
            "model_id": "openai/gpt-oss-20b",
            "complexity_level": 3,
            "current_load": 1,
            "strengths": ["code_generation", "fast_execution<tag>"],
        }
    )
    assert "background:#FFFFFF" in card_html
    assert "border:1px solid #E2E8F0" in card_html
    assert "background:#EFF6FF;color:#1D4ED8" in card_html
    assert "openai/gpt-oss-20b" in card_html
    assert "white-space:nowrap" in card_html
    assert "Level: 3 / 5" in card_html
    assert "Load: 1" in card_html
    assert "fast_execution&lt;tag&gt;" in card_html
    assert "<tag>" not in card_html

    empty_card = render_agent_card_html({"agent_id": "alpha", "strengths": []})
    assert ">none<" in empty_card


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_mode", [False, True])
async def test_preset2_live_cursor_pagination_records_last_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    fallback_mode: bool,
) -> None:
    """Preset 2 live run with records[-1] succeeds via repair or safe prose/code fallback."""
    from uacp.adapters.base import Adapter, AdapterCapabilities, CompiledRequest, LLMResult, Usage
    from uacp.adapters.enforcer import OutputViolation
    from uacp.agents.base import Agent
    from uacp.agents.task_division import Subtask, execute_worker_subtask
    from uacp.memory.whiteboard.inmem_backend import InMemoryWhiteboardBackend
    from uacp.protocol.capabilities import CapabilityRegistry
    from uacp.protocol.router import Router
    from uacp.protocol.transport.inproc import InProcessTransport

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")

    plan_payload = {
        "task_summary": "Diagnose pagination cache duplication and implement cursor pagination.",
        "subtasks": [
            {
                "id": "subtask-1",
                "title": "Pagination Cache Bug Root-Cause Analysis",
                "description": "Analyze offset-shift duplication on concurrent inserts.",
                "complexity_score": 8,
                "complexity_tier": "high",
                "required_capability": "analysis",
                "estimated_tokens": 500,
                "depends_on": [],
                "proposed_assignee": "alpha",
            },
            {
                "id": "subtask-2",
                "title": "Cursor-Pagination Helper & Pytest Suite",
                "description": "Write cursor pagination helper and pytest tests.",
                "complexity_score": 2,
                "complexity_tier": "low",
                "required_capability": "code_generation",
                "estimated_tokens": 600,
                "depends_on": ["subtask-1"],
                "proposed_assignee": "beta",
            },
        ],
    }
    alpha_worker_payload = {
        "subtask_id": "subtask-1",
        "status": "completed",
        "output": "Root cause: OFFSET/LIMIT skips/duplicates items when new records arrive.",
        "confidence": 0.95,
        "notes": "Completed analysis.",
    }
    raw_cursor_code = (
        "```python\n"
        "def paginate_cursor(records: list[dict], limit: int) -> tuple[list[dict], int | None]:\n"
        "    page = records[:limit]\n"
        "    next_cursor = page[-1]['id'] if len(records) > limit and page else None\n"
        "    return page, next_cursor\n"
        "```\n"
        "# Uses records[-1] cursor boundary safely without offset drift.\n"
        "def test_cursor_pagination():\n"
        "    rows = [{'id': 1}, {'id': 2}, {'id': 3}]\n"
        "    items, nxt = paginate_cursor(rows, 2)\n"
        "    assert items[-1]['id'] == 2 and nxt == 2\n"
    )
    beta_repaired_payload = {
        "subtask_id": "subtask-2",
        "status": "completed",
        "output": raw_cursor_code,
        "confidence": 0.94,
        "notes": "Repaired into valid JSON object.",
    }

    class _MockRoleAdapter(Adapter):
        def __init__(self, role_name: str) -> None:
            self.name = role_name
            self.capabilities = AdapterCapabilities(supports_native_schema=True, max_context=8192)
            self.calls = 0
            self.worker_calls = 0

        def compile(self, bound_doc, user_message):
            prompt = str(user_message)
            schema = bound_doc.document.output.schema if bound_doc.document.output else None
            from uacp.adapters.base import Message

            return CompiledRequest(
                provider="fake",
                model=f"fake-{self.name}",
                messages=[Message(role="user", content=prompt)],
                response_schema=schema,
                output_mode="native_schema",
            )

        async def invoke(self, request: CompiledRequest) -> LLMResult:
            self.calls += 1
            prompt_text = request.messages[0].content
            if self.name == "beta":
                if "Decompose the following task" in prompt_text:
                    txt = json.dumps(plan_payload)
                else:
                    self.worker_calls += 1
                    if fallback_mode or self.worker_calls == 1:
                        txt = raw_cursor_code
                    else:
                        txt = json.dumps(beta_repaired_payload)
            else:
                txt = json.dumps(alpha_worker_payload)
            return LLMResult(
                text=txt,
                content=txt,
                usage=Usage(input_tokens=40, output_tokens=30, requests=1),
            )

    alpha_adapter = _MockRoleAdapter("alpha")
    beta_adapter = _MockRoleAdapter("beta")
    monkeypatch.setattr(
        "frontend.helpers.get_adapter",
        lambda alias, **_kw: alpha_adapter if "alpha" in alias else beta_adapter,
    )
    monkeypatch.setattr("frontend.helpers.load_env", lambda: None)

    preset2_desc = get_example_tasks()["mixed_text"]["description"]
    res = await run_task_pipeline_stages(
        task_description=preset2_desc,
        mode="live",
        task_key="mixed_text",
        reload_env=False,
    )
    assert res["ok"] is True, res.get("error")
    assert res["error"] is None
    assert len(res["subtask_results"]) == 2
    sub2 = res["subtask_results"][1]
    assert sub2["executor"] == "beta"
    assert sub2["status"] == "completed"
    assert "items[-1]" in sub2["output"]
    assert "OutputViolation" not in res["merged_output"]
    if fallback_mode:
        assert sub2["schema_fallback"] is True
        assert "schema_fallback=True" in sub2["notes"]
        assert res["metric_cards"]["repairs"] >= 2
    else:
        assert sub2["schema_fallback"] is False
        assert res["metric_cards"]["repairs"] >= 1

    # Strict benchmark path still refuses unwrapped prose/code (preserves schema_ok strictness)
    always_raw_adapter = _MockRoleAdapter("beta")
    always_raw_adapter.invoke = (  # type: ignore[method-assign]
        lambda _req: __import__("asyncio").sleep(
            0,
            result=LLMResult(
                text=raw_cursor_code,
                content=raw_cursor_code,
                usage=Usage(input_tokens=10, output_tokens=10, requests=1),
            ),
        )
    )
    wb = InMemoryWhiteboardBackend()
    reg = CapabilityRegistry()
    transport = InProcessTransport()
    router = Router(registry=reg, whiteboard=wb, transport=transport)
    strict_agent = Agent(
        agent_id="beta",
        adapter=always_raw_adapter,
        router=router,
    )
    st = Subtask(
        id="subtask-2",
        title="Strict Check",
        description="Strict schema test",
        complexity_score=2,
        complexity_tier="low",
        required_capability="code_generation",
        proposed_assignee="beta",
    )
    with pytest.raises(OutputViolation) as strict_exc:
        await execute_worker_subtask(
            executor=strict_agent,
            executor_id="beta",
            worker_scl_path=Path("examples/task_worker.scl"),
            subtask=st,
            dependency_outputs={},
            session_id="strict-check",
            allow_prose_code_fallback=False,
        )
    err_str = f"{type(strict_exc.value).__name__}: {strict_exc.value}"
    assert err_str.startswith("OutputViolation: ")
    assert "OutputViolation: OutputViolation:" not in err_str

