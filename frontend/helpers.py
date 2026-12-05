"""Pure helper functions for the UACP-SCL Streamlit app.

All logic (config reading, difficulty rule adjustment, candidate ranking and
negotiation, 4-stage pipeline orchestration, timeline/metric formatting, and
benchmark comparison/verdict extraction) lives here without Streamlit imports so
every function can be unit tested directly. Never exposes or logs API keys.
"""

from __future__ import annotations

import contextlib
import html
import math
import os
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from examples.data.make_ledger import generate_clean_ledger, seed_anomalies

from uacp.adapters.base import Adapter
from uacp.adapters.registry import get_adapter, load_env, load_models_config
from uacp.agents.alpha_research import AlphaResearchAgent
from uacp.agents.beta_execution import BetaExecutionAgent
from uacp.agents.task_division import (
    SubtaskResult,
    TaskDivisionCoordinator,
    TaskPlan,
)
from uacp.benchmark.baseline import run_single_agent_benchmark
from uacp.benchmark.metrics import (
    BenchmarkRunMetrics,
    build_run_metrics,
    enrich_run_metrics,
    resolve_strongest_alias,
    sanitize_error_reason,
)
from uacp.benchmark.report import (
    CHART_SPECS,
    COMPLETED_ONLY_FIELDS,
    enrich_bundle_metrics,
    format_run_group_metric_cell,
    generate_benchmark_report,
    load_benchmark_results,
)
from uacp.benchmark.runner import (
    BenchmarkConfig,
    BenchmarkResultsBundle,
    estimate_max_calls,
    load_benchmark_config,
)
from uacp.memory.whiteboard.client import WhiteboardClient
from uacp.memory.whiteboard.inmem_backend import InMemoryWhiteboardBackend
from uacp.protocol.capabilities import AgentCard, CapabilityRegistry
from uacp.protocol.circuit_breaker import CircuitBreaker
from uacp.protocol.jsonrpc import JSONRPCErrorCode
from uacp.protocol.messages import (
    CircuitBreakerState,
    Intent,
    Party,
    TaskDelegationPayload,
    UACPMessage,
)
from uacp.protocol.negotiation import (
    AgentNegotiationContext,
    DefaultNegotiationPolicy,
    NegotiationAction,
    NegotiationDecision,
    NegotiationProposal,
)
from uacp.protocol.transport.inproc import InProcessTransport
from uacp.runner.metrics import validate_final_report_schema
from uacp.runner.recorder import RecordManager
from uacp.runner.task_division_runner import (
    BenchmarkTrackingAdapter,
    CallBudgetTracker,
    LLMCallUsage,
    MaxCallsExceededError,
    _RunWaitAccumulator,
    default_task_division_registry,
    run_single_agent_baseline,
    run_task_division_for_benchmark,
    track_sleep_waits,
)
from uacp.runner.trace import RunnerTracer, TracingRouter, TracingWhiteboardBackend
from uacp.scl.context import RuntimeContext, bind
from uacp.scl.parser import parse
from uacp.scl.validate import validate_strict

# ── Path & YAML Config Helpers ──────────────────────────────────────────────


def resolve_repo_path(rel_path: str | Path) -> Path:
    """Resolve a path relative to cwd or the repository root."""
    rel = Path(rel_path)
    if rel.is_absolute():
        return rel
    cwd_cand = Path.cwd() / rel
    if cwd_cand.exists():
        return cwd_cand
    here = Path(__file__).resolve().parent.parent
    repo_cand = here / rel
    if repo_cand.exists():
        return repo_cand
    return cwd_cand


def load_yaml_file(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary, raising a clear error if missing/invalid."""
    resolved = resolve_repo_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML mapping in configuration file: {resolved}")
    return raw


def load_decision_rules(path: str | Path | None = None) -> dict[str, Any]:
    """Load difficulty rubric, adjustments, assignment rule, and limits from YAML config."""
    cfg_path = path if path is not None else "config/decision_rules.yaml"
    data = load_yaml_file(cfg_path)
    limits = dict(data.get("limits") or {})
    env_hops = os.environ.get("UACP_MAX_HOPS", "").strip()
    if env_hops:
        with contextlib.suppress(ValueError):
            limits["max_hops"] = max(1, int(env_hops))
    data["limits"] = limits
    return data


def get_task_division_max_hops(benchmark_config_path: str | Path | None = None) -> int:
    """Resolve circuit-breaker max_hops for task-division runs (default from benchmark.yaml)."""
    env_hops = os.environ.get("UACP_MAX_HOPS", "").strip()
    if env_hops:
        with contextlib.suppress(ValueError):
            return max(1, int(env_hops))
    bench_cfg = load_benchmark_config(
        resolve_repo_path(benchmark_config_path) if benchmark_config_path else None
    )
    return max(1, int(bench_cfg.max_hops))


def load_models_yaml(path: str | Path | None = None) -> dict[str, Any]:
    """Load raw providers and aliases sections from config/models.yaml."""
    cfg_path = path if path is not None else "config/models.yaml"
    return load_yaml_file(cfg_path)


def get_model_metadata_map(
    models_config_path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Return non-secret provider, model_id, api_key_env, and limits keyed by alias."""
    raw = load_models_yaml(models_config_path)
    providers = raw.get("providers") or {}
    aliases = raw.get("aliases") or {}
    out: dict[str, dict[str, Any]] = {}

    for alias, entry in aliases.items():
        if not isinstance(entry, dict):
            continue
        provider_name = str(entry.get("provider", "unknown"))
        prov_cfg = providers.get(provider_name) or {}
        caps = prov_cfg.get("capabilities") or {}
        out[str(alias)] = {
            "alias": str(alias),
            "provider": provider_name,
            "model_id": str(entry.get("model_id", "")),
            "api_key_env": prov_cfg.get("api_key_env"),
            "max_context": caps.get("max_context"),
            "limits": dict(entry.get("limits") or {}),
        }
    return out


# ── Mode & Key Status Detection (Never Exposes Keys) ────────────────────────


def detect_environment_mode() -> str:
    """Detect whether any live provider credentials are configured.

    Returns 'live' if GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY is non-empty,
    otherwise 'replay'. Never logs or returns key values.
    """
    for key_name in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"):
        if os.environ.get(key_name, "").strip():
            return "live"
    return "replay"


def get_live_mode_status(
    *,
    models_config_path: str | Path | None = None,
    benchmark_config_path: str | Path | None = None,
    reload_env: bool = True,
) -> dict[str, Any]:
    """Check whether required API keys for configured agents are set in environment.

    Never reads, returns, or logs actual secret key values.
    """
    if reload_env:
        load_env()

    try:
        bench_cfg = load_benchmark_config(
            resolve_repo_path(benchmark_config_path) if benchmark_config_path else None
        )
        models_map = get_model_metadata_map(models_config_path)
    except Exception as exc:
        return {
            "live_available": False,
            "required_env_vars": [],
            "missing_env_vars": [],
            "message": f"Live unavailable: failed to read config ({exc}).",
        }

    aliases_to_check = [bench_cfg.alpha_alias, bench_cfg.beta_alias, bench_cfg.planner_alias]
    if bench_cfg.single_alias:
        aliases_to_check.append(bench_cfg.single_alias)

    required_env_vars: list[str] = []
    for alias in dict.fromkeys(aliases_to_check):
        meta = models_map.get(alias)
        env_var = meta.get("api_key_env") if meta else None
        if isinstance(env_var, str) and env_var.strip() and env_var not in required_env_vars:
            required_env_vars.append(env_var.strip())

    missing = [name for name in required_env_vars if not os.environ.get(name, "").strip()]
    if missing:
        return {
            "live_available": False,
            "required_env_vars": required_env_vars,
            "missing_env_vars": missing,
            "message": f"Live disabled: missing {', '.join(missing)} in .env or environment.",
        }

    return {
        "live_available": True,
        "required_env_vars": required_env_vars,
        "missing_env_vars": [],
        "message": "Live mode ready (configured provider keys detected).",
    }


def get_registry_agents(
    *,
    models_config_path: str | Path | None = None,
    benchmark_config_path: str | Path | None = None,
    load_overrides: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Build and inspect the CapabilityRegistry for sidebar display."""
    bench_cfg = load_benchmark_config(
        resolve_repo_path(benchmark_config_path) if benchmark_config_path else None
    )
    models_map = get_model_metadata_map(models_config_path)
    alpha_meta = models_map.get(bench_cfg.alpha_alias, {})
    beta_meta = models_map.get(bench_cfg.beta_alias, {})

    registry, agent_aliases = default_task_division_registry(
        alpha_engine=str(alpha_meta.get("provider", "gemini")),
        beta_engine=str(beta_meta.get("provider", "groq")),
        alpha_alias=bench_cfg.alpha_alias,
        beta_alias=bench_cfg.beta_alias,
    )
    return summarize_registry_cards(
        registry=registry,
        agent_aliases=agent_aliases,
        models_map=models_map,
        load_overrides=load_overrides,
    )


def summarize_registry_cards(
    *,
    registry: CapabilityRegistry,
    agent_aliases: dict[str, str],
    models_map: dict[str, dict[str, Any]],
    load_overrides: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Format registered AgentCards into sidebar/UI rows."""
    rows: list[dict[str, Any]] = []
    for agent_id, alias in agent_aliases.items():
        card = registry.get(agent_id)
        if card is None:
            continue
        meta = models_map.get(alias, {})
        cap = card.capabilities[0] if card.capabilities else None
        effective_load = (
            load_overrides.get(agent_id, card.current_load)
            if load_overrides is not None
            else card.current_load
        )
        rows.append(
            {
                "agent_id": card.agent_id,
                "role": card.role,
                "model_alias": alias,
                "provider": str(meta.get("provider", card.engine)),
                "model_id": str(meta.get("model_id", "")),
                "capability": cap.name if cap else "",
                "strengths": list(cap.strengths) if cap else [],
                "complexity_level": cap.complexity_level if cap else 1,
                "current_load": effective_load,
                "cost_hint": cap.cost_hint if cap else 0.0,
            }
        )
    return rows


# ── Example Tasks & Deterministic Ledger Generation ─────────────────────────


def get_example_tasks(
    benchmark_config_path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Return the three selectable example tasks driven by config/benchmark.yaml."""
    bench_cfg = load_benchmark_config(
        resolve_repo_path(benchmark_config_path) if benchmark_config_path else None
    )
    size_options = list(bench_cfg.sizes.keys())
    return {
        "ledger_audit": {
            "key": "ledger_audit",
            "label": "Data Pipeline Bug Audit & Auto-Patch (with dataset size)",
            "description": bench_cfg.task_description,
            "has_ledger": True,
            "size_options": size_options,
            "size_descriptions": {k: v.description for k, v in bench_cfg.sizes.items()},
        },
        "mixed_text": {
            "key": "mixed_text",
            "label": "Bug Diagnosis + Python Fix & Unit Tests (mixed difficulty)",
            "description": (
                "Analyze why a paginated API response cache can return duplicate or stale items "
                "when new records are inserted between page requests, explain the root cause and "
                "fix strategy, then write a clean Python cursor-pagination helper with type hints "
                "and pytest unit tests."
            ),
            "has_ledger": False,
            "size_options": [],
            "size_descriptions": {},
        },
        "simple_single": {
            "key": "simple_single",
            "label": "Python Input Validator Utility (simple single-subtask)",
            "description": (
                "Write a Python helper function to validate an email format and check minimum "
                "password rules (8+ characters, 1 number, 1 uppercase), plus 4 sample test cases."
            ),
            "has_ledger": False,
            "size_options": [],
            "size_descriptions": {},
        },
    }


def build_example_ledger(
    size_name: str,
    *,
    benchmark_config_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], BenchmarkConfig]:
    """Generate deterministic anomalous ledger and ground truth for a size preset."""
    cfg = load_benchmark_config(
        resolve_repo_path(benchmark_config_path) if benchmark_config_path else None
    )
    if size_name not in cfg.sizes:
        raise KeyError(f"Unknown dataset size '{size_name}'. Available: {', '.join(cfg.sizes)}")
    preset = cfg.sizes[size_name]
    clean = generate_clean_ledger(
        batches=preset.batches,
        entries_per_batch=preset.entries_per_batch,
        seed=cfg.base_seed,
    )
    ledger, ground_truth = seed_anomalies(clean, seed=cfg.base_seed)
    return ledger, ground_truth, cfg


# ── Difficulty Rubric (1-5) & Deterministic Rule Adjustments ────────────────


def build_rubric_table_rows(rules: dict[str, Any]) -> list[dict[str, Any]]:
    """Format the 1-5 difficulty rubric from config for display."""
    rubric = rules.get("difficulty_rubric") or {}
    levels = rubric.get("levels") or []
    return [
        {
            "Level": int(item.get("level", 1)),
            "Category": str(item.get("label", "")),
            "Criteria": str(item.get("description", "")),
            "Target Agent": str(item.get("typical_agent", "")),
        }
        for item in levels
    ]


def map_ai_score_to_difficulty(raw_score: int, rules: dict[str, Any]) -> int:
    """Convert raw planner score (1-10 or 1-5) into the 1-5 rubric scale from config."""
    rubric = rules.get("difficulty_rubric") or {}
    min_lvl = int(rubric.get("min_level", 1))
    max_lvl = int(rubric.get("max_level", 5))
    divisor = max(1, int(rubric.get("ai_to_rubric_divisor", 2)))
    ai_max = int(rubric.get("ai_score_max", 10))
    if ai_max <= max_lvl:
        return max(min_lvl, min(max_lvl, int(raw_score)))
    mapped = math.ceil(int(raw_score) / divisor)
    return max(min_lvl, min(max_lvl, mapped))


def _subtask_needs_code(subtask: dict[str, Any], needs_code_rule: dict[str, Any]) -> bool:
    req_cap = str(subtask.get("required_capability", "")).lower()
    cap_matches = {str(c).lower() for c in (needs_code_rule.get("capabilities") or [])}
    if req_cap and req_cap in cap_matches:
        return True
    haystack = f"{subtask.get('title', '')} {subtask.get('description', '')}".lower()
    keywords = [str(kw).lower() for kw in (needs_code_rule.get("keywords") or [])]
    return any(kw in haystack for kw in keywords)


def _has_code_generation_primary_strength(subtask: dict[str, Any]) -> bool:
    """Return True when code_generation is already declared as the primary strength/capability."""
    req_cap = str(
        subtask.get("Required Capability") or subtask.get("required_capability") or ""
    ).strip().lower()
    if req_cap == "code_generation":
        return True
    raw_strengths = subtask.get("required_strengths")
    if isinstance(raw_strengths, list) and raw_strengths:
        return str(raw_strengths[0]).strip().lower() == "code_generation"
    return False


def adjust_subtask_difficulty(
    subtask: dict[str, Any] | Any,
    *,
    input_chars: int = 0,
    ledger_entries: int = 0,
    rules: dict[str, Any],
) -> dict[str, Any]:
    """Compute AI difficulty (1-5), capped rule adjustments (+1 max), and adjusted difficulty."""
    st_dict = subtask.model_dump() if hasattr(subtask, "model_dump") else dict(subtask)
    rubric = rules.get("difficulty_rubric") or {}
    min_lvl = int(rubric.get("min_level", 1))
    max_lvl = int(rubric.get("max_level", 5))

    if "difficulty" in st_dict and st_dict["difficulty"] is not None:
        ai_difficulty = max(min_lvl, min(max_lvl, int(st_dict["difficulty"])))
    else:
        raw_score = int(st_dict.get("complexity_score", 5))
        ai_difficulty = map_ai_score_to_difficulty(raw_score, rules)

    depends_on = list(st_dict.get("depends_on") or [])
    adj_rules = {str(r.get("name", "")): r for r in (rules.get("adjustments") or [])}

    raw_delta = 0
    reasons: list[str] = []

    input_rule = adj_rules.get("input_size")
    if input_rule and not depends_on:
        char_thr = int(input_rule.get("input_chars_threshold", 2500))
        entry_thr = int(input_rule.get("ledger_entries_threshold", 25))
        if ledger_entries >= entry_thr or input_chars >= char_thr:
            d = int(input_rule.get("delta", 1))
            raw_delta += d
            if ledger_entries >= entry_thr:
                reasons.append(
                    f"input size (+{d}: {ledger_entries} ledger entries >= {entry_thr})"
                )
            else:
                reasons.append(f"input size (+{d}: {input_chars} chars >= {char_thr})")

    code_primary = _has_code_generation_primary_strength(st_dict)
    code_rule = adj_rules.get("needs_code")
    needs_code = bool((code_rule and _subtask_needs_code(st_dict, code_rule)) or code_primary)
    if needs_code and code_rule is not None and not code_primary:
        d = int(code_rule.get("delta", 1))
        raw_delta += d
        reasons.append(f"needs code (+{d})")

    dep_rule = adj_rules.get("has_dependencies")
    has_deps = bool(dep_rule and len(depends_on) >= int(dep_rule.get("min_dependencies", 1)))
    if has_deps and dep_rule is not None:
        d = int(dep_rule.get("delta", 1))
        raw_delta += d
        reasons.append(f"has dependencies (+{d}: {', '.join(depends_on)})")

    max_adj_delta = int((rules.get("limits") or {}).get("max_difficulty_adjustment", 1))
    delta_total = min(max_adj_delta, raw_delta)
    if raw_delta > max_adj_delta:
        reasons.append(f"total capped at +{max_adj_delta}")

    adjusted = max(min_lvl, min(max_lvl, ai_difficulty + delta_total))
    return {
        "ai_difficulty": ai_difficulty,
        "adjusted_difficulty": adjusted,
        "adjustment_reasons": reasons,
        "needs_code": needs_code,
        "has_dependencies": has_deps,
    }


def build_plan_table_rows(
    plan: TaskPlan | dict[str, Any],
    *,
    input_chars: int = 0,
    ledger_entries: int = 0,
    rules: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build Plan table rows with AI difficulty (1-5), adjusted difficulty, and reasons."""
    plan_dict = plan.model_dump() if hasattr(plan, "model_dump") else dict(plan)
    rows: list[dict[str, Any]] = []
    for st in plan_dict.get("subtasks", []):
        st_dict = st.model_dump() if hasattr(st, "model_dump") else dict(st)
        adj = adjust_subtask_difficulty(
            st_dict,
            input_chars=input_chars,
            ledger_entries=ledger_entries,
            rules=rules,
        )
        reasons_list = adj["adjustment_reasons"]
        reasons_text = "; ".join(reasons_list) if reasons_list else "None"
        deps = list(st_dict.get("depends_on") or [])
        rows.append(
            {
                "Subtask ID": str(st_dict.get("id", "")),
                "Title": str(st_dict.get("title", "")),
                "Description": str(st_dict.get("description", "")),
                "AI Difficulty": adj["ai_difficulty"],
                "Adjusted Difficulty": adj["adjusted_difficulty"],
                "Adjustment Reasons": reasons_text,
                "Dependencies": ", ".join(deps) if deps else "None",
                "Required Capability": str(st_dict.get("required_capability", "")),
                "_needs_code": adj["needs_code"],
                "_estimated_tokens": int(st_dict.get("estimated_tokens", 800)),
            }
        )
    return rows


# ── Candidate Ranking, Negotiation & Assignment Explanations ────────────────


def format_plan_display_rows(plan_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip internal helper keys from plan rows for UI table rendering."""
    cols = (
        "Subtask ID",
        "Title",
        "Description",
        "AI Difficulty",
        "Adjusted Difficulty",
        "Adjustment Reasons",
        "Dependencies",
    )
    return [{col: row.get(col) for col in cols} for row in plan_rows]


def infer_required_strengths(
    subtask: dict[str, Any],
    *,
    needs_code: bool = False,
) -> list[str]:
    """Infer desired capability strength tags for a subtask."""
    explicit = subtask.get("required_strengths")
    if isinstance(explicit, list):
        return [str(s) for s in explicit]
    if needs_code or "code" in str(
        subtask.get("Required Capability") or subtask.get("required_capability") or ""
    ).lower():
        return ["code_generation", "execution"]
    req_cap = str(
        subtask.get("Required Capability") or subtask.get("required_capability") or ""
    ).lower()
    desc = (
        f"{subtask.get('Title', '')} {subtask.get('Description', '')} "
        f"{subtask.get('title', '')} {subtask.get('description', '')}"
    ).lower()

    if "audit" in req_cap or "audit" in desc or "anomaly" in desc:
        return ["audit", "analysis"]
    if (
        "remediation" in req_cap
        or "code" in desc
        or "format" in desc
        or "draft" in desc
        or "summar" in desc
    ):
        return ["execution"]
    if "analy" in desc or "policy" in desc or "risk" in desc or "reason" in desc:
        return ["analysis", "reasoning"]
    return []


def _evaluate_candidate_eligibility(
    *,
    card: AgentCard,
    adjusted_difficulty: int,
    required_strengths: list[str],
    effective_load: int,
    max_load: int,
) -> dict[str, Any]:
    cap = card.capabilities[0] if card.capabilities else None
    level = cap.complexity_level if cap else 1
    strengths = list(cap.strengths) if cap else []
    cost = cap.cost_hint if cap else 0.0
    latency = cap.avg_latency_ms if cap else 0.0
    matched = [s for s in required_strengths if s in strengths]

    exclusion: str | None = None
    if level < adjusted_difficulty:
        exclusion = f"level too low (level {level} < difficulty {adjusted_difficulty})"
    elif effective_load >= max_load:
        exclusion = f"load too high (load {effective_load} >= max {max_load})"

    return {
        "agent_id": card.agent_id,
        "card": card,
        "level": level,
        "strengths": strengths,
        "matched_strengths": matched,
        "load": effective_load,
        "cost_hint": cost,
        "latency_ms": latency,
        "exclusion": exclusion,
    }


def _negotiate_with_policy_sync(
    *,
    subtask_id: str,
    subtask_text: str,
    adjusted_difficulty: int,
    required_strengths: list[str],
    candidate: dict[str, Any],
    policy: DefaultNegotiationPolicy,
    max_rounds: int,
    estimated_tokens: int,
) -> tuple[bool, int, str, str]:
    """Run local DefaultNegotiationPolicy rounds (1..max_rounds) for a candidate."""
    proposal = NegotiationProposal(
        subtask_id=subtask_id,
        subtask_text=subtask_text,
        difficulty=adjusted_difficulty,
        required_strengths=required_strengths,
        deadline_s=30.0,
        token_budget=max(100, estimated_tokens),
    )
    context = AgentNegotiationContext(
        agent_id=candidate["agent_id"],
        complexity_level=candidate["level"],
        strengths=candidate["strengths"],
        current_load=candidate["load"],
        capabilities=[c.name for c in candidate["card"].capabilities],
        card=candidate["card"],
    )

    last_decision: NegotiationDecision | None = None
    for round_num in range(1, max_rounds + 1):
        decision = policy.evaluate(proposal, context, round_num=round_num)
        last_decision = decision
        if decision.action == NegotiationAction.accept:
            return True, round_num, decision.reason_code, decision.reason
        if decision.action == NegotiationAction.reject:
            return False, round_num, decision.reason_code, f"rejected ({decision.reason})"
        if decision.action == NegotiationAction.no_agreement:
            return False, round_num, decision.reason_code, f"no agreement ({decision.reason})"
        if decision.action == NegotiationAction.counter:
            if decision.proposal is None or round_num >= max_rounds:
                return (
                    False,
                    round_num,
                    "MAX_ROUNDS_REACHED",
                    f"no agreement after {round_num} round(s): {decision.reason}",
                )
            proposal = decision.proposal

    reason = last_decision.reason if last_decision else "exceeded maximum negotiation rounds"
    return False, max_rounds, "NO_AGREEMENT", f"no agreement ({reason})"


def assign_subtasks_with_rules(
    *,
    plan_rows: list[dict[str, Any]],
    registry: CapabilityRegistry,
    agent_aliases: dict[str, str],
    models_map: dict[str, dict[str, Any]],
    rules: dict[str, Any],
    initial_loads: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Assign each subtask deterministically using config rules and DefaultNegotiationPolicy.

    Pure synchronous version used both by unit tests and the pipeline (which also
    transmits real UACP negotiate messages over the Router).
    """
    limits = rules.get("limits") or {}
    max_rounds = int(limits.get("max_negotiation_rounds", 2))
    max_load = int(limits.get("max_agent_load", 5))
    policy = DefaultNegotiationPolicy(max_load=max_load, max_rounds=max_rounds)

    loads: dict[str, int] = dict(initial_loads or {})
    for aid in agent_aliases:
        card = registry.get(aid)
        if card is not None and aid not in loads:
            loads[aid] = card.current_load

    assignments: list[dict[str, Any]] = []

    for row in plan_rows:
        sub_id = str(row["Subtask ID"])
        adj_diff = int(row["Adjusted Difficulty"])
        needs_code = bool(row.get("_needs_code", False))
        req_strengths = infer_required_strengths(row, needs_code=needs_code)

        evals: list[dict[str, Any]] = []
        for aid in agent_aliases:
            card = registry.get(aid)
            if card is None:
                continue
            evals.append(
                _evaluate_candidate_eligibility(
                    card=card,
                    adjusted_difficulty=adj_diff,
                    required_strengths=req_strengths,
                    effective_load=loads.get(aid, card.current_load),
                    max_load=max_load,
                )
            )

        eligible = [e for e in evals if e["exclusion"] is None]
        eligible.sort(
            key=lambda e: (
                -len(e["matched_strengths"]),
                e["load"],
                e["cost_hint"],
                e["latency_ms"],
                e["agent_id"],
            )
        )

        chosen: dict[str, Any] | None = None
        rounds_used = 1
        escalated = False
        other_reasons: list[str] = []

        for e in evals:
            if e["exclusion"] is not None:
                other_reasons.append(f"{e['agent_id']}: {e['exclusion']}")

        for cand in eligible:
            if chosen is not None:
                if req_strengths and not cand["matched_strengths"]:
                    other_reasons.append(
                        f"{cand['agent_id']}: rejected "
                        f"(lacks required strengths {req_strengths})"
                    )
                    continue
                reason_bits: list[str] = []
                if len(cand["matched_strengths"]) < len(chosen["matched_strengths"]):
                    reason_bits.append("fewer strengths matched")
                elif cand["load"] > chosen["load"]:
                    reason_bits.append(f"higher load ({cand['load']} > {chosen['load']})")
                elif cand["cost_hint"] > chosen["cost_hint"]:
                    reason_bits.append("higher cost")
                else:
                    reason_bits.append(f"lower rank than {chosen['agent_id']}")
                other_reasons.append(
                    f"{cand['agent_id']}: not chosen ({', '.join(reason_bits)})"
                )
                continue

            # Primary strict pass: require matched strengths when strengths are specified
            accepted, rounds_used, _code, neg_reason = _negotiate_with_policy_sync(
                subtask_id=sub_id,
                subtask_text=str(row.get("Description", row.get("Title", ""))),
                adjusted_difficulty=adj_diff,
                required_strengths=req_strengths,
                candidate=cand,
                policy=policy,
                max_rounds=max_rounds,
                estimated_tokens=int(row.get("_estimated_tokens", 800)),
            )
            if accepted:
                chosen = cand
            else:
                other_reasons.append(f"{cand['agent_id']}: {neg_reason}")

        # Capability-escalation fallback: if strict strength matching yielded zero eligible
        # acceptances, escalate to the highest-level available agent with level >= adj_diff.
        if chosen is None and eligible:
            fallback_order = sorted(
                eligible,
                key=lambda e: (
                    -e["level"],
                    e["load"],
                    e["cost_hint"],
                    e["latency_ms"],
                    e["agent_id"],
                ),
            )
            for cand in fallback_order:
                accepted, fb_rounds, _code, _neg_reason = _negotiate_with_policy_sync(
                    subtask_id=sub_id,
                    subtask_text=str(row.get("Description", row.get("Title", ""))),
                    adjusted_difficulty=adj_diff,
                    required_strengths=[],
                    candidate=cand,
                    policy=policy,
                    max_rounds=max_rounds,
                    estimated_tokens=int(row.get("_estimated_tokens", 800)),
                )
                if accepted:
                    chosen = cand
                    rounds_used = fb_rounds
                    escalated = True
                    prefix = f"{cand['agent_id']}: "
                    other_reasons = [
                        r
                        for r in other_reasons
                        if not (r.startswith(prefix) and "rejected" in r)
                    ]
                    break

        if chosen is not None:
            aid = chosen["agent_id"]
            alias = agent_aliases.get(aid, "")
            model_id = str((models_map.get(alias) or {}).get("model_id", alias))
            matched_str = (
                ", ".join(chosen["matched_strengths"])
                if chosen["matched_strengths"]
                else "general"
            )
            round_word = "round" if rounds_used == 1 else "rounds"
            if escalated:
                low_specialists = [
                    e for e in evals if e["level"] < adj_diff and e["matched_strengths"]
                ]
                if not low_specialists:
                    low_specialists = [e for e in evals if e["level"] < adj_diff]
                if len(low_specialists) == 1:
                    spec = low_specialists[0]
                    esc_reason = (
                        f"escalated to {aid} (level {chosen['level']}): "
                        f"adjusted difficulty {adj_diff} exceeded specialist "
                        f"{spec['agent_id']}'s level {spec['level']}"
                    )
                elif low_specialists:
                    spec_desc = ", ".join(
                        f"{e['agent_id']} (level {e['level']})" for e in low_specialists
                    )
                    esc_reason = (
                        f"escalated to {aid} (level {chosen['level']}): "
                        f"adjusted difficulty {adj_diff} exceeded specialists {spec_desc}"
                    )
                else:
                    esc_reason = (
                        f"escalated to {aid} (level {chosen['level']}): "
                        f"fallback across capabilities for difficulty {adj_diff}"
                    )
                why_text = (
                    f"{esc_reason}; load {chosen['load']}; "
                    f"accepted in {rounds_used} {round_word}"
                )
            else:
                why_text = (
                    f"difficulty {adj_diff} is within level {chosen['level']}; "
                    f"strengths match {matched_str}; "
                    f"load {chosen['load']}; accepted in {rounds_used} {round_word}"
                )
            loads[aid] = loads.get(aid, 0) + 1
            assignments.append(
                {
                    "subtask_id": sub_id,
                    "assigned": True,
                    "chosen_agent": aid,
                    "model_alias": alias,
                    "model_id": model_id,
                    "agent_level": chosen["level"],
                    "adjusted_difficulty": adj_diff,
                    "negotiation_rounds": rounds_used,
                    "escalated": escalated,
                    "why": why_text,
                    "other_candidates": "; ".join(other_reasons) if other_reasons else "None",
                    "required_strengths": req_strengths,
                }
            )
        else:
            assignments.append(
                {
                    "subtask_id": sub_id,
                    "assigned": False,
                    "chosen_agent": "Unassigned",
                    "model_alias": "-",
                    "model_id": "-",
                    "agent_level": 0,
                    "adjusted_difficulty": adj_diff,
                    "negotiation_rounds": rounds_used,
                    "why": (
                        f"no available agent could satisfy difficulty {adj_diff} "
                        "within negotiation and load limits"
                    ),
                    "other_candidates": "; ".join(other_reasons) if other_reasons else "None",
                    "required_strengths": req_strengths,
                }
            )

    return assignments


def build_assignment_table_rows(assignments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Format assignment outcomes into display rows for the Assignment table."""
    rows: list[dict[str, Any]] = []
    for a in assignments:
        model_label = (
            f"{a['model_alias']} ({a['model_id']})"
            if a.get("model_alias") and a["model_alias"] != "-"
            else "-"
        )
        rows.append(
            {
                "Subtask": str(a.get("subtask_id", "")),
                "Chosen Agent": str(a.get("chosen_agent", "Unassigned")),
                "Model": model_label,
                "Agent Level": int(a.get("agent_level", 0)),
                "Why": str(a.get("why", "")),
                "Other Candidates Considered": str(a.get("other_candidates", "None")),
            }
        )
    return rows


# ── Metrics, Per-Agent Breakdown, & Timeline Formatters ─────────────────────


def build_task_metric_cards(
    *,
    wall_time_s: float,
    calls: Sequence[LLMCallUsage | dict[str, Any]],
    repairs: int,
    breaker_status: dict[str, Any],
) -> dict[str, Any]:
    """Compute top-level metric cards for Tab 1 (Run a task)."""
    total_tokens = 0
    for c in calls:
        if isinstance(c, dict):
            total_tokens += int(c.get("total_tokens", 0))
        else:
            total_tokens += int(getattr(c, "total_tokens", 0))
    return {
        "total_time_s": round(max(0.0, float(wall_time_s)), 3),
        "total_tokens": total_tokens,
        "llm_calls": len(calls),
        "repairs": int(repairs),
        "hops": int(breaker_status.get("current_hop", 0)),
        "max_hops": int(breaker_status.get("max_hops", 5)),
        "halted": bool(breaker_status.get("tripped", False)),
        "halt_reason": breaker_status.get("halt_reason"),
    }


def build_per_agent_table(
    *,
    calls: Sequence[LLMCallUsage | dict[str, Any]],
    subtask_results: Sequence[SubtaskResult | dict[str, Any]],
    agent_aliases: dict[str, str],
    models_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate subtasks handled, tokens, LLM calls, and time per agent."""
    subtask_counts: dict[str, int] = defaultdict(int)
    subtask_times: dict[str, float] = defaultdict(float)
    for res in subtask_results:
        r_dict = res.model_dump() if hasattr(res, "model_dump") else dict(res)
        executor = str(r_dict.get("executor", "unknown"))
        subtask_counts[executor] += 1
        subtask_times[executor] += float(r_dict.get("execution_time_s", 0.0))

    token_totals: dict[str, int] = defaultdict(int)
    call_counts: dict[str, int] = defaultdict(int)
    call_times: dict[str, float] = defaultdict(float)
    planning_times: dict[str, float] = defaultdict(float)
    seen_models: dict[str, str] = {}

    for c in calls:
        c_dict = c.model_dump() if hasattr(c, "model_dump") else dict(c)
        aid = str(c_dict.get("agent_id", "unknown"))
        dur = float(c_dict.get("duration_s", 0.0))
        token_totals[aid] += int(c_dict.get("total_tokens", 0))
        call_counts[aid] += 1
        call_times[aid] += dur
        if str(c_dict.get("intent", "")) == "task_planning":
            planning_times[aid] += dur
        if c_dict.get("alias") or c_dict.get("model_id"):
            alias = str(c_dict.get("alias", ""))
            mid = str(c_dict.get("model_id", ""))
            seen_models[aid] = f"{alias} ({mid})" if mid and mid != alias else (alias or mid)

    all_agents = list(
        dict.fromkeys([*agent_aliases.keys(), *subtask_counts.keys(), *call_counts.keys()])
    )
    rows: list[dict[str, Any]] = []
    for aid in all_agents:
        if aid not in seen_models:
            alias = agent_aliases.get(aid, "")
            mid = str((models_map.get(alias) or {}).get("model_id", ""))
            seen_models[aid] = f"{alias} ({mid})" if alias and mid else (alias or "-")
        elapsed = max(call_times[aid], subtask_times[aid] + planning_times[aid])
        rows.append(
            {
                "Agent": aid,
                "Model": seen_models[aid],
                "Subtasks Handled": subtask_counts[aid],
                "Tokens": token_totals[aid],
                "LLM Calls": call_counts[aid],
                "Time (s)": round(elapsed, 3),
            }
        )
    return rows


# ── End-to-End 4-Stage Pipeline Execution (Live or Offline Replay) ───────────


def _load_replay_adapters_for_scenario(
    *,
    replay_path: Path,
    scenario_key: str | None,
    alpha_alias: str,
    beta_alias: str,
) -> tuple[Adapter, Adapter]:
    if not replay_path.is_file():
        raise FileNotFoundError(
            f"Recorded replay fixture not found at '{replay_path}'. "
            "Switch to Live mode or restore the recorded fixture."
        )
    all_records = RecordManager.load_records(replay_path)
    if scenario_key:
        scoped = [r for r in all_records if r.get("scenario") == scenario_key]
        records = scoped if scoped else all_records
    else:
        records = all_records

    from uacp.runner.recorder import ReplayAdapter

    models_map = get_model_metadata_map()
    a_meta = models_map.get(alpha_alias, {})
    b_meta = models_map.get(beta_alias, {})
    alpha_adapter = ReplayAdapter(
        alias=alpha_alias,
        records=records,
        name=str(a_meta.get("provider", "fake")),
        model_id=str(a_meta.get("model_id", "")),
    )
    beta_adapter = ReplayAdapter(
        alias=beta_alias,
        records=records,
        name=str(b_meta.get("provider", "fake")),
        model_id=str(b_meta.get("model_id", "")),
    )
    return alpha_adapter, beta_adapter


def _detect_scenario_key(
    *,
    task_key: str | None,
    dataset_size: str,
    task_description: str,
    example_tasks: dict[str, dict[str, Any]],
) -> str:
    if task_key == "ledger_audit":
        return f"ledger_audit:{dataset_size}"
    if task_key in ("mixed_text", "simple_single"):
        return task_key
    norm = task_description.strip()
    for key, info in example_tasks.items():
        if norm == str(info.get("description", "")).strip():
            return f"ledger_audit:{dataset_size}" if key == "ledger_audit" else key
    return "mixed_text"


def build_message_timeline_rows(events: list[dict[str, Any]] | list[Any]) -> list[dict[str, Any]]:
    """Build clean protocol timeline rows (preferring message.delivered + halt events)."""
    delivered: list[dict[str, Any]] = []
    handled: list[dict[str, Any]] = []
    halts: list[dict[str, Any]] = []

    for ev in events:
        data = (
            ev.data
            if hasattr(ev, "data")
            else (ev.get("data", {}) if isinstance(ev, dict) else {})
        )
        event_type = (
            ev.event_type
            if hasattr(ev, "event_type")
            else (ev.get("event_type", "") if isinstance(ev, dict) else "")
        )
        if event_type == "message.delivered":
            delivered.append(
                {
                    "Hop": int(data.get("hop", len(delivered) + 1)),
                    "Sender": str(data.get("sender", "unknown")),
                    "Recipient": str(data.get("recipient", "unknown")),
                    "Intent": str(data.get("intent", "task_delegation")),
                }
            )
        elif event_type == "agent.message_handled":
            handled.append(
                {
                    "Hop": int(data.get("hop", len(handled) + 1)),
                    "Sender": str(data.get("sender", "unknown")),
                    "Recipient": str(data.get("agent_id", "unknown")),
                    "Intent": str(data.get("intent", "handled")),
                }
            )
        elif event_type == "session.halted":
            halts.append(
                {
                    "Hop": "HALT",
                    "Sender": "circuit_breaker",
                    "Recipient": "session",
                    "Intent": f"session.halted: {data.get('reason', 'Hop limit exceeded')}",
                }
            )

    rows = delivered if delivered else handled
    return [*rows, *halts]


async def run_task_pipeline_stages(
    *,
    task_description: str,
    mode: str = "replay",
    task_key: str | None = None,
    dataset_size: str = "small",
    replay_file: str | Path = "examples/recorded/task_division_offline.json",
    rules_path: str | Path | None = None,
    models_config_path: str | Path | None = None,
    benchmark_config_path: str | Path | None = None,
    max_hops: int | None = None,
    on_stage: Callable[[str, str, Any], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    reload_env: bool = True,
) -> dict[str, Any]:
    """Execute Plan -> Assign -> Execute -> Merge across two UACP agents.

    In 'replay' mode, zero network calls are made (ReplayAdapter only).
    Catches runtime failures and returns a user-friendly error without stack traces.
    """
    def _emit(stage: str, state: str, payload: Any = None) -> None:
        if on_stage is not None:
            on_stage(stage, state, payload)

    try:
        rules = load_decision_rules(rules_path)
        models_map = get_model_metadata_map(models_config_path)
        bench_cfg = load_benchmark_config(
            resolve_repo_path(benchmark_config_path) if benchmark_config_path else None
        )
        example_tasks = get_example_tasks(benchmark_config_path)
        alpha_alias = bench_cfg.alpha_alias
        beta_alias = bench_cfg.beta_alias
        planner_alias = bench_cfg.planner_alias or beta_alias
        if max_hops is not None:
            effective_max_hops = max(1, int(max_hops))
        else:
            effective_max_hops = get_task_division_max_hops(benchmark_config_path)
        max_rounds = int((rules.get("limits") or {}).get("max_negotiation_rounds", 2))
        max_load = int((rules.get("limits") or {}).get("max_agent_load", 5))

        is_ledger_task = task_key == "ledger_audit" or (
            task_description.strip() == bench_cfg.task_description.strip()
        )
        ledger: list[dict[str, Any]] = []
        if is_ledger_task:
            ledger, _, _ = build_example_ledger(
                dataset_size, benchmark_config_path=benchmark_config_path
            )

        planner_raw: Adapter | None = None
        if mode == "live":
            status = get_live_mode_status(
                models_config_path=models_config_path,
                benchmark_config_path=benchmark_config_path,
                reload_env=reload_env,
            )
            if not status["live_available"]:
                return {"ok": False, "error": status["message"]}
            alpha_raw = get_adapter(alpha_alias)
            beta_raw = get_adapter(beta_alias)
            if planner_alias not in (alpha_alias, beta_alias):
                planner_raw = get_adapter(planner_alias)
        else:
            scenario_key = _detect_scenario_key(
                task_key=task_key,
                dataset_size=dataset_size,
                task_description=task_description,
                example_tasks=example_tasks,
            )
            alpha_raw, beta_raw = _load_replay_adapters_for_scenario(
                replay_path=resolve_repo_path(replay_file),
                scenario_key=scenario_key,
                alpha_alias=alpha_alias,
                beta_alias=beta_alias,
            )
            if planner_alias not in (alpha_alias, beta_alias):
                _, planner_raw = _load_replay_adapters_for_scenario(
                    replay_path=resolve_repo_path(replay_file),
                    scenario_key=scenario_key,
                    alpha_alias=alpha_alias,
                    beta_alias=planner_alias,
                )

        wait_acc = _RunWaitAccumulator()
        alpha_tracked = BenchmarkTrackingAdapter(
            alpha_raw,
            alias=alpha_alias,
            agent_id="alpha",
            model_id=str((models_map.get(alpha_alias) or {}).get("model_id", "")),
            wait_acc=wait_acc,
            clock=clock,
        )
        beta_tracked = BenchmarkTrackingAdapter(
            beta_raw,
            alias=beta_alias,
            agent_id="beta",
            model_id=str((models_map.get(beta_alias) or {}).get("model_id", "")),
            wait_acc=wait_acc,
            clock=clock,
        )
        planner_tracked: BenchmarkTrackingAdapter | None = None
        if planner_raw is not None:
            planner_tracked = BenchmarkTrackingAdapter(
                planner_raw,
                alias=planner_alias,
                agent_id="planner",
                model_id=str((models_map.get(planner_alias) or {}).get("model_id", "")),
                wait_acc=wait_acc,
                clock=clock,
            )

        raw_wb = InMemoryWhiteboardBackend()
        session_id = await raw_wb.create_session(ttl_s=3600.0, max_hops=effective_max_hops)
        quiet_tracer = RunnerTracer(console=None)
        quiet_tracer.console.quiet = True
        whiteboard = TracingWhiteboardBackend(raw_wb, tracer=quiet_tracer)
        coord_wb = WhiteboardClient(whiteboard, session_id=session_id, author="coordinator")
        if is_ledger_task:
            await coord_wb.put("ledger.v1", ledger)
            await coord_wb.put("ledger", ledger)

        transport = InProcessTransport()
        registry, agent_aliases = default_task_division_registry(
            alpha_engine=str((models_map.get(alpha_alias) or {}).get("provider", "gemini")),
            beta_engine=str((models_map.get(beta_alias) or {}).get("provider", "groq")),
            alpha_alias=alpha_alias,
            beta_alias=beta_alias,
        )
        breaker = CircuitBreaker(whiteboard=whiteboard, max_hops=effective_max_hops)
        router = TracingRouter(
            tracer=quiet_tracer,
            whiteboard=whiteboard,
            transport=transport,
            registry=registry,
            circuit_breaker=breaker,
            max_hops=effective_max_hops,
        )

        alpha_cap = registry.get("alpha").capabilities[0]  # type: ignore[union-attr]
        beta_cap = registry.get("beta").capabilities[0]  # type: ignore[union-attr]

        wb_alpha = WhiteboardClient(whiteboard, session_id=session_id, author="alpha")
        wb_beta = WhiteboardClient(whiteboard, session_id=session_id, author="beta")

        alpha_agent = AlphaResearchAgent(
            agent_id="alpha",
            scl_path=resolve_repo_path("examples/financial_auditor.scl"),
            adapter=alpha_tracked,
            alias=alpha_alias,
            whiteboard=wb_alpha,
            router=router,
            card=registry.get("alpha"),
            capabilities=[alpha_cap],
            entries_per_batch=bench_cfg.alpha_chunk_size,
            max_llm_calls=bench_cfg.alpha_max_llm_calls,
            negotiation_policy=DefaultNegotiationPolicy(
                max_load=max_load, max_rounds=max_rounds
            ),
        )
        beta_agent = BetaExecutionAgent(
            agent_id="beta",
            scl_path=resolve_repo_path("examples/beta_mitigator.scl"),
            adapter=beta_tracked,
            alias=beta_alias,
            whiteboard=wb_beta,
            router=router,
            card=registry.get("beta"),
            capabilities=[beta_cap],
            timeout_s=bench_cfg.sandbox_timeout_s,
            negotiation_policy=DefaultNegotiationPolicy(
                max_load=max_load, max_rounds=max_rounds
            ),
        )

        async def _alpha_transport(req: Any) -> Any:
            msg = req.params if hasattr(req, "params") else req
            if getattr(msg, "intent", None) == Intent.negotiate:
                return await alpha_agent.handle(msg)
            return {"status": "acknowledged"}

        async def _beta_transport(req: Any) -> Any:
            msg = req.params if hasattr(req, "params") else req
            if getattr(msg, "intent", None) == Intent.negotiate:
                return await beta_agent.handle(msg)
            if is_ledger_task:
                return await beta_agent.handle(msg)
            return {"status": "acknowledged"}

        transport.register_agent("alpha", _alpha_transport)
        transport.register_agent("beta", _beta_transport)

        if planner_alias == alpha_alias:
            planner_agent: Any = alpha_agent
            planner_call_tracker = alpha_tracked
        elif planner_alias == beta_alias or planner_tracked is None:
            planner_agent = beta_agent
            planner_call_tracker = beta_tracked
        else:
            planner_agent = AlphaResearchAgent(
                agent_id="planner",
                scl_path=resolve_repo_path("examples/task_planner.scl"),
                adapter=planner_tracked,
                alias=planner_alias,
                whiteboard=coord_wb,
                router=router,
            )
            planner_call_tracker = planner_tracked

        coordinator = TaskDivisionCoordinator(
            planner_agent=planner_agent,
            worker_agents={"alpha": alpha_agent, "beta": beta_agent},
            router=router,
            whiteboard=coord_wb,
            planner_scl_path=resolve_repo_path("examples/task_planner.scl"),
            worker_scl_path=resolve_repo_path("examples/task_worker.scl"),
        )

        t0 = clock()
        halted_error: str | None = None

        sleep_adapters = [alpha_raw, beta_raw]
        if planner_raw is not None:
            sleep_adapters.append(planner_raw)

        async with track_sleep_waits(sleep_adapters, clock, wait_acc):
            # Stage 1: Plan
            _emit("Plan", "running", None)
            planner_call_tracker.current_intent = "task_planning"
            plan = await coordinator.decompose_task(task_description)
            input_chars = len(task_description)
            plan_rows = build_plan_table_rows(
                plan,
                input_chars=input_chars,
                ledger_entries=len(ledger),
                rules=rules,
            )
            plan_display_rows = format_plan_display_rows(plan_rows)
            _emit("Plan", "complete", plan_display_rows)

            # Stage 2: Assign (compute candidate evaluations & dispatch UACP negotiate)
            _emit("Assign", "running", None)
            assignments = assign_subtasks_with_rules(
                plan_rows=plan_rows,
                registry=registry,
                agent_aliases=agent_aliases,
                models_map=models_map,
                rules=rules,
            )
            for a in assignments:
                if not a["assigned"]:
                    continue
                target_id = a["chosen_agent"]
                neg_msg = UACPMessage(
                    correlation_id=session_id,
                    trace_id=f"neg-{a['subtask_id']}",
                    sender=Party(agent_id="coordinator"),
                    recipient=Party(agent_id=target_id),
                    intent=Intent.negotiate,
                    payload={
                        "proposal": {
                            "subtask_id": a["subtask_id"],
                            "subtask_text": a["why"],
                            "difficulty": a["adjusted_difficulty"],
                            "required_strengths": [],
                            "deadline_s": 30.0,
                            "token_budget": 900,
                        },
                        "round": 1,
                        "whiteboard_session_ref": session_id,
                    },
                    circuit_breaker=CircuitBreakerState(
                        max_hops=effective_max_hops,
                        current_hop=0,
                    ),
                )
                neg_resp = await router.send(
                    neg_msg, recipient_agent_id=target_id, session_id=session_id
                )
                if neg_resp.error is not None and neg_resp.error.code in (
                    JSONRPCErrorCode.HOP_LIMIT_EXCEEDED,
                    JSONRPCErrorCode.QUOTA_EXCEEDED,
                    JSONRPCErrorCode.SESSION_EXPIRED,
                ):
                    halted_error = neg_resp.error.message
                    break

            assignment_rows = build_assignment_table_rows(assignments)
            _emit("Assign", "complete", assignment_rows)

            # Stage 3: Execute
            _emit("Execute", "running", None)
            assignment_map = {a["subtask_id"]: a["chosen_agent"] for a in assignments}
            ordered_subtasks = plan.get_topological_order()
            subtask_results: list[SubtaskResult] = []
            audit_done = False

            if not breaker.is_session_halted(session_id) and halted_error is None:
                for st in ordered_subtasks:
                    executor_id = assignment_map.get(st.id, "alpha")
                    if executor_id == "Unassigned":
                        subtask_results.append(
                            SubtaskResult(
                                subtask_id=st.id,
                                executor="Unassigned",
                                status="failed",
                                output="Skipped execution: no eligible agent accepted subtask.",
                                confidence=0.0,
                                notes="Unassigned",
                                execution_time_s=0.0,
                            )
                        )
                        continue

                    executor = coordinator.workers.get(executor_id, alpha_agent)
                    dep_outputs: dict[str, Any] = {}
                    for dep_id in st.depends_on:
                        with contextlib.suppress(KeyError):
                            val = await coord_wb.get(f"subtask_result.{dep_id}")
                            if isinstance(val, dict):
                                dep_outputs[dep_id] = val.get("output", "")
                            elif val is not None:
                                dep_outputs[dep_id] = str(val)

                    is_audit = is_ledger_task and not audit_done and (
                        executor_id == "alpha" or st.required_capability == "financial_audit"
                    )
                    is_remediation = is_ledger_task and not is_audit and (
                        executor_id == "beta"
                        or st.required_capability
                        in ("remediation_execution", "ledger_remediation")
                    )

                    del_payload = TaskDelegationPayload(
                        instruction=st.description,
                        whiteboard_session_ref=session_id,
                    ).model_dump()
                    del_payload.update(
                        {
                            "task_id": st.id,
                            "task_description": st.description,
                            "dependency_outputs": dep_outputs,
                        }
                    )
                    if is_remediation:
                        del_payload["findings_key"] = "findings.v1"

                    del_msg = UACPMessage(
                        correlation_id=session_id,
                        trace_id=f"exec-{st.id}",
                        sender=Party(agent_id="coordinator"),
                        recipient=Party(agent_id=executor_id),
                        intent=Intent.task_delegation,
                        payload=del_payload,
                        circuit_breaker=CircuitBreakerState(
                            max_hops=effective_max_hops,
                            current_hop=0,
                        ),
                    )

                    sub_t0 = clock()
                    if is_remediation:
                        beta_tracked.current_intent = "ledger_remediation"
                    elif is_audit:
                        alpha_tracked.current_intent = "financial_audit"
                    elif executor_id == "alpha":
                        alpha_tracked.current_intent = f"exec_{st.id}"
                    else:
                        beta_tracked.current_intent = f"exec_{st.id}"

                    resp = await router.send(
                        del_msg, recipient_agent_id=executor_id, session_id=session_id
                    )
                    if resp.error is not None:
                        halted_error = resp.error.message
                        break

                    if is_audit:
                        audit_done = True
                        report, _u, _rep = await alpha_agent.audit_ledger(
                            ledger=ledger,
                            instruction=st.description,
                            session_id=session_id,
                            entries_per_batch=bench_cfg.alpha_chunk_size,
                            max_llm_calls=bench_cfg.alpha_max_llm_calls,
                        )
                        await wb_alpha.write_model("findings.v1", report)
                        res = SubtaskResult(
                            subtask_id=st.id,
                            executor=executor_id,
                            status="completed" if report.audit_complete else "failed",
                            output=(
                                f"Detected {report.total_anomalies} data corruption anomalies "
                                f"across {report.metadata.get('processed_chunks', 0)} chunk(s)."
                            ),
                            confidence=1.0 if report.audit_complete else 0.5,
                            notes=f"status={report.status}",
                            execution_time_s=round(max(0.0, clock() - sub_t0), 4),
                        )
                    elif is_remediation:
                        res_payload = (
                            resp.result.get("payload", {})
                            if isinstance(resp.result, dict)
                            else {}
                        )
                        beta_status = str(res_payload.get("status", "failure"))
                        res = SubtaskResult(
                            subtask_id=st.id,
                            executor=executor_id,
                            status="completed" if beta_status == "success" else "failed",
                            output=str(res_payload.get("summary", "Remediation completed.")),
                            confidence=1.0 if beta_status == "success" else 0.0,
                            notes="Sandbox verified",
                            execution_time_s=round(max(0.0, clock() - sub_t0), 4),
                        )
                    else:
                        prev_scl = executor.scl_path
                        executor.scl_path = coordinator.worker_scl_path
                        try:
                            worker_out, _ = await executor.run_llm(
                                user_message=f"Execute subtask: {st.title}\n{st.description}",
                                runtime_data={
                                    "subtask": st.model_dump(mode="json"),
                                    "dependency_outputs": dep_outputs,
                                },
                                session_id=session_id,
                                intent=f"exec_{st.id}",
                            )
                        finally:
                            executor.scl_path = prev_scl
                        exec_s = round(max(0.0, clock() - sub_t0), 4)
                        if isinstance(worker_out, dict):
                            res = SubtaskResult(
                                subtask_id=st.id,
                                executor=executor_id,
                                status=worker_out.get("status", "completed"),
                                output=str(worker_out.get("output", "")),
                                confidence=float(worker_out.get("confidence", 1.0)),
                                notes=str(worker_out.get("notes", "")),
                                execution_time_s=exec_s,
                            )
                        else:
                            res = SubtaskResult(
                                subtask_id=st.id,
                                executor=executor_id,
                                status="completed",
                                output=str(worker_out),
                                confidence=1.0,
                                notes="",
                                execution_time_s=exec_s,
                            )

                    await coord_wb.put(f"subtask_result.{st.id}", res.model_dump(mode="json"))
                    subtask_results.append(res)

            _emit("Execute", "complete", subtask_results)

            # Stage 4: Merge
            _emit("Merge", "running", None)
            wall_time_s = max(0.0, clock() - t0)
            events = await whiteboard.events(session_id)
            state = await whiteboard.get_state(session_id)

            merged_blocks = [f"### Task Summary\n{plan.task_summary}"]
            for r in subtask_results:
                merged_blocks.append(f"**{r.subtask_id} ({r.executor}, {r.status}):**\n{r.output}")
            final_report = state.get("final_report.v1", {}).get("value")
            if isinstance(final_report, dict):
                verif = final_report.get("verification") or {}
                merged_blocks.append(
                    f"**Verification:** passed={verif.get('passed')} — {verif.get('details', '')}"
                )
            if halted_error:
                merged_blocks.append(f"**Session Halted:** {halted_error}")
            merged_output = "\n\n".join(merged_blocks)
            await coord_wb.put("merged_result.v1", merged_output)

            schema_repairs = sum(
                int(ev.data.get("repairs", 0))
                for ev in events
                if ev.event_type == "agent.llm_call" and isinstance(ev.data, dict)
            )
            code_repairs = 0
            if isinstance(final_report, dict) and isinstance(final_report.get("metadata"), dict):
                code_repairs = int(final_report["metadata"].get("repairs_attempted", 0))
            total_repairs = schema_repairs + code_repairs

            all_calls = [*alpha_tracked.calls, *beta_tracked.calls]
            if planner_tracked is not None:
                all_calls.extend(planner_tracked.calls)
            timeline_rows = build_message_timeline_rows(events)
            breaker_status = evaluate_circuit_breaker_status(
                events, max_hops=effective_max_hops
            )
            if halted_error and not breaker_status["tripped"]:
                breaker_status["tripped"] = True
                breaker_status["halt_reason"] = halted_error
                breaker_status["color"] = "red"

            metric_cards = build_task_metric_cards(
                wall_time_s=wall_time_s,
                calls=all_calls,
                repairs=total_repairs,
                breaker_status=breaker_status,
            )
            per_agent_rows = build_per_agent_table(
                calls=all_calls,
                subtask_results=subtask_results,
                agent_aliases=agent_aliases,
                models_map=models_map,
            )
            result_bundle = {
                "ok": True,
                "mode": mode,
                "plan_summary": plan.task_summary,
                "plan_rows": plan_display_rows,
                "assignment_rows": assignment_rows,
                "subtask_results": [r.model_dump(mode="json") for r in subtask_results],
                "merged_output": merged_output,
                "timeline_rows": timeline_rows,
                "breaker_status": breaker_status,
                "metric_cards": metric_cards,
                "per_agent_rows": per_agent_rows,
                "final_report": final_report,
                "error": halted_error,
            }
            _emit("Merge", "complete", result_bundle)
            return result_bundle

    except Exception as exc:
        clean_err = sanitize_error_reason(f"{type(exc).__name__}: {exc}")
        return {"ok": False, "error": clean_err}


# ── Benchmark Loading, Comparison Tables, Charts, Verdict & Live Compare ───


def resolve_benchmark_results_path(results_dir: str | Path = "results") -> dict[str, Any]:
    """Resolve the newest benchmark results JSON via latest pointer or canonical files."""
    base = resolve_repo_path(results_dir)
    if not base.is_dir():
        return {
            "found": False,
            "path": None,
            "pointer_path": None,
            "error": f"Results directory not found: {base}",
        }

    for ptr_name, canon_name in (
        ("latest.json", "benchmark_results.json"),
        ("DRYRUN_latest.json", "DRYRUN_benchmark_results.json"),
    ):
        ptr_path = base / ptr_name
        if ptr_path.is_file():
            try:
                import json

                ptr_data = json.loads(ptr_path.read_text(encoding="utf-8"))
                target_name = ptr_data.get("latest_filename") or ptr_data.get("canonical_filename")
                if isinstance(target_name, str) and (base / target_name).is_file():
                    return {
                        "found": True,
                        "path": base / target_name,
                        "pointer_path": ptr_path,
                        "error": None,
                    }
                raw_latest = ptr_data.get("latest")
                if isinstance(raw_latest, str):
                    cand = resolve_repo_path(raw_latest)
                    if cand.is_file():
                        return {
                            "found": True,
                            "path": cand,
                            "pointer_path": ptr_path,
                            "error": None,
                        }
            except Exception:
                pass

        canon_path = base / canon_name
        if canon_path.is_file():
            return {
                "found": True,
                "path": canon_path,
                "pointer_path": None,
                "error": None,
            }

    return {
        "found": False,
        "path": None,
        "pointer_path": None,
        "error": (
            "No benchmark results file found in 'results/'. Run "
            "`uacp benchmark run --dry-run` or `uacp benchmark run` first."
        ),
    }


def load_benchmark_bundle_safe(
    path: str | Path,
) -> tuple[BenchmarkResultsBundle | None, str | None]:
    """Load and validate a BenchmarkResultsBundle without raising exceptions to the UI."""
    try:
        bundle = load_benchmark_results(resolve_repo_path(path))
        return bundle, None
    except Exception as exc:
        return None, sanitize_error_reason(f"Could not load benchmark results: {exc}")


def get_benchmark_metadata(
    bundle: BenchmarkResultsBundle,
    source_path: str | Path,
    pointer_path: str | Path | None = None,
) -> dict[str, Any]:
    """Extract source file, timestamp, dry-run flag, and model metadata from bundle."""
    models_desc: list[str] = []
    for role_label, alias in (
        ("Single-Agent", bundle.single_alias),
        ("Multi-Agent Planner", bundle.planner_alias),
        ("Multi-Agent Alpha", bundle.alpha_alias),
        ("Multi-Agent Beta", bundle.beta_alias),
    ):
        meta = bundle.models.get(alias)
        if meta is not None:
            models_desc.append(f"{role_label}: `{alias}` ({meta.provider}: `{meta.model_id}`)")
        else:
            models_desc.append(f"{role_label}: `{alias}`")

    return {
        "source_file": str(source_path),
        "pointer_file": str(pointer_path) if pointer_path else None,
        "timestamp_utc": bundle.timestamp_utc,
        "repeats": bundle.repeats,
        "sizes": list(bundle.sizes),
        "is_dry_run": bundle.is_dry_run,
        "banner": bundle.banner or ("DRY RUN - NOT REAL RESULTS" if bundle.is_dry_run else ""),
        "models_lines": models_desc,
    }


def _filter_runs_for_size(
    bundle: BenchmarkResultsBundle,
    size_name: str,
) -> tuple[list[BenchmarkRunMetrics], list[BenchmarkRunMetrics]]:
    if size_name == "All sizes":
        sa = [r for r in bundle.runs if r.system == "single_agent"]
        ma = [r for r in bundle.runs if r.system == "multi_agent"]
    else:
        sa = [r for r in bundle.runs if r.size == size_name and r.system == "single_agent"]
        ma = [r for r in bundle.runs if r.size == size_name and r.system == "multi_agent"]
    return sa, ma


def build_benchmark_comparison_rows(
    bundle: BenchmarkResultsBundle,
    size_name: str,
) -> list[dict[str, str]]:
    """Build side-by-side comparison table separating completed-run stats from failure rates."""
    enriched = enrich_bundle_metrics(bundle)
    sa_runs, ma_runs = _filter_runs_for_size(enriched, size_name)
    specs = [
        ("active_time_s", "Active Time (s)", "s"),
        ("total_tokens", "Total Tokens", "tok"),
        ("strong_model_tokens", "Strong-Model Tokens", "tok"),
        ("estimated_cost_usd", "Estimated Cost (USD / 1k runs)", "usd_1k"),
        ("fast_model_offload_pct", "Fast-Model Offload (%)", "pct"),
        ("llm_calls", "LLM Calls", "calls"),
        ("f1", "Detection F1", "score"),
        ("fix_rate", "Fix Rate", "score"),
    ]
    rows: list[dict[str, str]] = []
    for field, label, unit in specs:
        rows.append(
            {
                "Metric": label,
                "Single-Agent": format_run_group_metric_cell(sa_runs, field, unit),
                "Multi-Agent": format_run_group_metric_cell(ma_runs, field, unit),
            }
        )

    def _schema_str(runs: list[BenchmarkRunMetrics]) -> str:
        if not runs:
            return "N/A"
        ok = sum(1 for r in runs if r.schema_ok)
        pct = (ok / len(runs)) * 100.0
        return f"{pct:.1f}% ({ok}/{len(runs)})"

    rows.insert(
        6,
        {
            "Metric": "Schema Pass Rate",
            "Single-Agent": _schema_str(sa_runs),
            "Multi-Agent": _schema_str(ma_runs),
        },
    )
    return rows


def build_benchmark_chart_data(
    bundle: BenchmarkResultsBundle,
    size_name: str,
) -> dict[str, list[dict[str, Any]]]:
    """Build chart datasets (completed runs for time/tokens/cost, all runs for F1)."""
    enriched = enrich_bundle_metrics(bundle)
    sa_runs, ma_runs = _filter_runs_for_size(enriched, size_name)
    wanted = {field: label for field, label, _ in CHART_SPECS if field != "fix_rate"}
    charts: dict[str, list[dict[str, Any]]] = {}

    for field, label in wanted.items():
        if field in COMPLETED_ONLY_FIELDS:
            sa_target = [r for r in sa_runs if r.schema_ok]
            ma_target = [r for r in ma_runs if r.schema_ok]
        else:
            sa_target = sa_runs
            ma_target = ma_runs
        scale = 1000.0 if field == "estimated_cost_usd" else 1.0
        sa_vals = [
            float(getattr(r, field)) * scale
            for r in sa_target
            if getattr(r, field, None) is not None
        ]
        ma_vals = [
            float(getattr(r, field)) * scale
            for r in ma_target
            if getattr(r, field, None) is not None
        ]
        if field == "estimated_cost_usd" and not sa_vals and not ma_vals:
            continue
        sa_mean = round(sum(sa_vals) / len(sa_vals), 4) if sa_vals else 0.0
        ma_mean = round(sum(ma_vals) / len(ma_vals), 4) if ma_vals else 0.0
        charts[field] = [
            {"System": "Single-Agent", label: sa_mean},
            {"System": "Multi-Agent", label: ma_mean},
        ]
    return charts


def get_benchmark_verdict(bundle: BenchmarkResultsBundle) -> dict[str, Any]:
    """Compute benchmark verdict strictly via uacp.benchmark.report.generate_benchmark_report."""
    if not bundle.runs:
        msg = "No benchmark runs available to compute verdict."
        return {"headline": msg, "lines": [msg], "markdown": msg}

    with tempfile.TemporaryDirectory() as tmp_dir:
        artifacts = generate_benchmark_report(bundle, output_dir=Path(tmp_dir))
        md_text = artifacts.markdown_path.read_text(encoding="utf-8")

    verdict_lines: list[str] = []
    in_verdict = False
    for line in md_text.splitlines():
        stripped = line.strip()
        if stripped == "## Verdict":
            in_verdict = True
            continue
        if in_verdict and stripped.startswith("## "):
            break
        if in_verdict and stripped:
            verdict_lines.append(stripped)

    if not verdict_lines:
        verdict_lines = [f"- **Overall:** {artifacts.verdict_summary}"]

    return {
        "headline": artifacts.verdict_summary,
        "lines": verdict_lines,
        "markdown": "\n".join(verdict_lines),
    }


def estimate_live_comparison_calls(
    *,
    task_key: str | None,
    dataset_size: str = "small",
    task_description: str = "",
    benchmark_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Estimate expected and worst-case maximum LLM calls for one live comparison."""
    cfg = load_benchmark_config(
        resolve_repo_path(benchmark_config_path) if benchmark_config_path else None
    )
    is_ledger = task_key == "ledger_audit" or (
        task_description.strip() == cfg.task_description.strip()
    )
    if is_ledger:
        est = estimate_max_calls(cfg, [dataset_size], repeats=1)
        return {
            "is_ledger": True,
            "size": dataset_size,
            "expected_calls": est.expected_total_calls,
            "max_calls": est.max_total_calls,
            "single_alias": cfg.single_alias or cfg.alpha_alias,
            "alpha_alias": cfg.alpha_alias,
            "beta_alias": cfg.beta_alias,
            "planner_alias": cfg.planner_alias,
        }

    # Text task: 1 single-agent (+2 schema repairs) + multi-agent planner/workers (+repairs)
    return {
        "is_ledger": False,
        "size": "text",
        "expected_calls": 4,
        "max_calls": 15,
        "single_alias": cfg.single_alias or cfg.alpha_alias,
        "alpha_alias": cfg.alpha_alias,
        "beta_alias": cfg.beta_alias,
        "planner_alias": cfg.planner_alias,
    }


async def run_single_live_comparison(
    *,
    task_description: str,
    task_key: str | None = None,
    dataset_size: str = "small",
    models_config_path: str | Path | None = None,
    benchmark_config_path: str | Path | None = None,
    clock: Callable[[], float] = time.perf_counter,
    reload_env: bool = True,
) -> dict[str, Any]:
    """Run one live single-agent vs multi-agent comparison on Tab 1's task."""
    status = get_live_mode_status(
        models_config_path=models_config_path,
        benchmark_config_path=benchmark_config_path,
        reload_env=reload_env,
    )
    if not status["live_available"]:
        return {"ok": False, "error": status["message"]}

    try:
        cfg = load_benchmark_config(
            resolve_repo_path(benchmark_config_path) if benchmark_config_path else None
        )
        models_map = get_model_metadata_map(models_config_path)
        alpha_meta = models_map.get(cfg.alpha_alias, {})
        beta_meta = models_map.get(cfg.beta_alias, {})
        registry, agent_aliases = default_task_division_registry(
            alpha_engine=str(alpha_meta.get("provider", "gemini")),
            beta_engine=str(beta_meta.get("provider", "groq")),
            alpha_alias=cfg.alpha_alias,
            beta_alias=cfg.beta_alias,
        )
        strong_alias = resolve_strongest_alias(registry, agent_aliases)
        single_alias = cfg.single_alias or strong_alias

        est = estimate_live_comparison_calls(
            task_key=task_key,
            dataset_size=dataset_size,
            task_description=task_description,
            benchmark_config_path=benchmark_config_path,
        )
        budget = CallBudgetTracker(max_calls=int(est["max_calls"]))
        is_ledger = bool(est["is_ledger"])

        model_id_by_alias = {
            alias: str(meta.get("model_id", ""))
            for alias, meta in models_map.items()
        }

        if is_ledger:
            ledger, ground_truth, _ = build_example_ledger(
                dataset_size, benchmark_config_path=benchmark_config_path
            )
            sa_metrics = await run_single_agent_benchmark(
                task_description=task_description,
                ledger=ledger,
                ground_truth=ground_truth,
                size=dataset_size,
                repeat=1,
                seed=cfg.base_seed,
                single_alias=single_alias,
                alpha_alias=cfg.alpha_alias,
                beta_alias=cfg.beta_alias,
                sandbox_timeout_s=cfg.sandbox_timeout_s,
                chars_per_token=cfg.chars_per_token,
                budget=budget,
                clock=clock,
            )
            sa_metrics = enrich_run_metrics(
                sa_metrics,
                pricing_map=cfg.reference_pricing_per_1m_usd,
                model_id_by_alias=model_id_by_alias,
                default_strong_alias=strong_alias,
            )
            ma_res = await run_task_division_for_benchmark(
                task_description=task_description,
                ledger=ledger,
                alpha_alias=cfg.alpha_alias,
                beta_alias=cfg.beta_alias,
                planner_alias=cfg.planner_alias,
                entries_per_batch=cfg.alpha_chunk_size,
                max_llm_calls=cfg.alpha_max_llm_calls,
                max_hops=cfg.max_hops,
                sandbox_timeout_s=cfg.sandbox_timeout_s,
                budget=budget,
                clock=clock,
            )
            ma_schema_ok = bool(
                ma_res.final_report and validate_final_report_schema(ma_res.final_report)[0]
            )
            rem_anoms: int | None = None
            if ma_res.final_report and isinstance(ma_res.final_report.get("metadata"), dict):
                meta = ma_res.final_report["metadata"]
                if "remaining_anomalies" in meta:
                    rem_anoms = int(meta["remaining_anomalies"])
            ma_metrics = build_run_metrics(
                size=dataset_size,
                repeat=1,
                seed=cfg.base_seed,
                system="multi_agent",
                wall_time_s=ma_res.wall_time_s,
                waited_s=ma_res.waited_s,
                calls=ma_res.calls,
                strong_model_alias=strong_alias,
                repairs=ma_res.repairs,
                schema_ok=ma_schema_ok,
                findings=ma_res.findings,
                ground_truth=ground_truth,
                initial_ledger=ledger,
                remaining_anomalies_count=rem_anoms,
                hops=ma_res.hops,
                subtask_count=ma_res.subtask_count,
                error_reason=ma_res.error_reason,
                reference_pricing_per_1m_usd=cfg.reference_pricing_per_1m_usd,
                model_id_by_alias=model_id_by_alias,
            )

            def _fmt_cost(val: float | None) -> str:
                return f"${val * 1000.0:,.3f}" if val is not None else "N/A"

            def _fmt_pct(val: float | None) -> str:
                return f"{val:.1f}%" if val is not None else "N/A"

            rows = [
                {
                    "Metric": "Active Time (s)",
                    "Single-Agent": f"{sa_metrics.active_time_s:.3f}",
                    "Multi-Agent": f"{ma_metrics.active_time_s:.3f}",
                },
                {
                    "Metric": "Total Tokens",
                    "Single-Agent": str(sa_metrics.total_tokens),
                    "Multi-Agent": str(ma_metrics.total_tokens),
                },
                {
                    "Metric": "Strong-Model Tokens",
                    "Single-Agent": str(sa_metrics.strong_model_tokens),
                    "Multi-Agent": str(ma_metrics.strong_model_tokens),
                },
                {
                    "Metric": "Estimated Cost (USD / 1k runs)",
                    "Single-Agent": _fmt_cost(sa_metrics.estimated_cost_usd),
                    "Multi-Agent": _fmt_cost(ma_metrics.estimated_cost_usd),
                },
                {
                    "Metric": "Fast-Model Offload (%)",
                    "Single-Agent": _fmt_pct(sa_metrics.fast_model_offload_pct),
                    "Multi-Agent": _fmt_pct(ma_metrics.fast_model_offload_pct),
                },
                {
                    "Metric": "LLM Calls",
                    "Single-Agent": str(sa_metrics.llm_calls),
                    "Multi-Agent": str(ma_metrics.llm_calls),
                },
                {
                    "Metric": "Schema Valid",
                    "Single-Agent": "Pass" if sa_metrics.schema_ok else "Fail",
                    "Multi-Agent": "Pass" if ma_metrics.schema_ok else "Fail",
                },
                {
                    "Metric": "Detection F1",
                    "Single-Agent": f"{sa_metrics.f1:.3f}",
                    "Multi-Agent": f"{ma_metrics.f1:.3f}",
                },
                {
                    "Metric": "Fix Rate",
                    "Single-Agent": f"{sa_metrics.fix_rate:.3f}",
                    "Multi-Agent": f"{ma_metrics.fix_rate:.3f}",
                },
            ]
            return {"ok": True, "rows": rows, "is_ledger": True}

        # General text task comparison
        raw_single = get_adapter(single_alias)
        wait_acc = _RunWaitAccumulator()
        tracked_single = BenchmarkTrackingAdapter(
            raw_single,
            alias=single_alias,
            agent_id="single_agent",
            budget=budget,
            wait_acc=wait_acc,
            clock=clock,
        )
        async with track_sleep_waits([raw_single], clock, wait_acc):
            sa_res = await run_single_agent_baseline(
                task=task_description,
                adapter=tracked_single,
                scl_path=resolve_repo_path("examples/task_worker.scl"),
            )
        ma_out = await run_task_pipeline_stages(
            task_description=task_description,
            mode="live",
            task_key=task_key,
            dataset_size=dataset_size,
            models_config_path=models_config_path,
            benchmark_config_path=benchmark_config_path,
            clock=clock,
            reload_env=reload_env,
        )
        if not ma_out.get("ok"):
            return {"ok": False, "error": ma_out.get("error", "Multi-agent run failed.")}

        sa_active = max(0.0, sa_res.wall_time_seconds - wait_acc.waited_s)
        ma_cards = ma_out["metric_cards"]
        ma_strong_tok = sum(
            int(r["Tokens"])
            for r in ma_out["per_agent_rows"]
            if strong_alias in str(r["Model"]) or r["Agent"] == "alpha"
        )
        rows = [
            {
                "Metric": "Active Time (s)",
                "Single-Agent": f"{sa_active:.3f}",
                "Multi-Agent": f"{ma_cards['total_time_s']:.3f}",
            },
            {
                "Metric": "Total Tokens",
                "Single-Agent": str(sa_res.total_tokens),
                "Multi-Agent": str(ma_cards["total_tokens"]),
            },
            {
                "Metric": "Strong-Model Tokens",
                "Single-Agent": str(sa_res.total_tokens),
                "Multi-Agent": str(ma_strong_tok),
            },
            {
                "Metric": "LLM Calls",
                "Single-Agent": str(len(tracked_single.calls)),
                "Multi-Agent": str(ma_cards["llm_calls"]),
            },
            {
                "Metric": "Schema Valid",
                "Single-Agent": "Pass" if sa_res.passed_schema else "Fail",
                "Multi-Agent": "Pass" if not ma_cards["halted"] else "Halted",
            },
        ]
        return {"ok": True, "rows": rows, "is_ledger": False}

    except MaxCallsExceededError:
        return {"ok": False, "error": "Stopped cleanly: reached maximum LLM call cap."}
    except Exception as exc:
        return {"ok": False, "error": sanitize_error_reason(f"{type(exc).__name__}: {exc}")}


# ── Legacy / Existing Helper Signatures Preserved for Compatibility ─────────


def parse_and_validate_scl(scl_content: str) -> dict[str, Any]:
    """Parse and strictly validate SCL contract source."""
    diagnostics: list[dict[str, Any]] = []
    if not scl_content.strip():
        return {
            "valid": False,
            "ast": None,
            "diagnostics": [{"line": 1, "message": "SCL document is empty"}],
        }
    try:
        doc = parse(scl_content)
        validate_strict(doc)
        return {
            "valid": True,
            "ast": doc.model_dump(mode="json"),
            "diagnostics": [],
        }
    except Exception as exc:
        line_num = getattr(exc, "line", 1) or 1
        diagnostics.append({"line": line_num, "message": str(exc)})
        return {"valid": False, "ast": None, "diagnostics": diagnostics}


def compile_for_providers(
    scl_content: str,
    runtime_data: dict[str, Any],
) -> dict[str, Any]:
    """Bind runtime data into SCL AST and compile requests for multiple providers."""
    res: dict[str, Any] = {
        "gemini": None,
        "openai_compat": None,
        "ollama": None,
        "error": None,
    }
    try:
        doc = parse(scl_content)
        validate_strict(doc)

        data_dict = dict(runtime_data)
        if "data" not in data_dict:
            data_dict["data"] = dict(data_dict)
        if "runtime" not in data_dict:
            data_dict["runtime"] = {"payload": dict(data_dict)}

        ctx = RuntimeContext(data_dict)
        bound_doc = bind(doc, ctx)
        sub_doc = bound_doc.to_document()

        system_inst = sub_doc.identity.body.strip() if sub_doc.identity else ""
        gemini_contents: list[dict[str, Any]] = []
        for ex in sub_doc.examples:
            gemini_contents.append({"role": "user", "parts": [ex.input.strip()]})
            gemini_contents.append({"role": "model", "parts": [ex.output.strip()]})

        user_content_parts = [f"{v.name}:\n{v.template or ''}" for v in sub_doc.variables]
        gemini_contents.append({"role": "user", "parts": user_content_parts})

        res["gemini"] = {
            "system_instruction": system_inst,
            "contents": gemini_contents,
            "output_schema": sub_doc.output.schema if sub_doc.output else None,
        }

        openai_messages: list[dict[str, str]] = []
        if system_inst:
            openai_messages.append({"role": "system", "content": system_inst})
        for ex in sub_doc.examples:
            openai_messages.append({"role": "user", "content": ex.input.strip()})
            openai_messages.append({"role": "assistant", "content": ex.output.strip()})
        openai_messages.append({"role": "user", "content": "\n\n".join(user_content_parts)})

        has_schema = bool(sub_doc.output and sub_doc.output.format == "json_schema")
        res["openai_compat"] = {
            "messages": openai_messages,
            "response_format": {"type": "json_object"} if has_schema else None,
        }

        ollama_model = "local_default"
        with contextlib.suppress(Exception):
            local_cfg = load_models_config().get("local_default")
            if local_cfg is not None:
                ollama_model = local_cfg.model_id
        res["ollama"] = {
            "model": ollama_model,
            "messages": openai_messages,
            "stream": False,
            "format": "json" if has_schema else "",
        }
    except Exception as exc:
        res["error"] = str(exc)

    return res


def format_trace_timeline(events: list[dict[str, Any]] | list[Any]) -> list[dict[str, Any]]:
    """Format raw Whiteboard or Router events into a structured message timeline."""
    rows: list[dict[str, Any]] = []
    for ev in events:
        data = (
            ev.data
            if hasattr(ev, "data")
            else (ev.get("data", {}) if isinstance(ev, dict) else {})
        )
        event_type = (
            ev.event_type
            if hasattr(ev, "event_type")
            else (ev.get("event_type", "") if isinstance(ev, dict) else "")
        )
        if event_type == "message.delivered":
            rows.append(
                {
                    "hop": data.get("hop", len(rows) + 1),
                    "sender": data.get("sender", "unknown"),
                    "recipient": data.get("recipient", "unknown"),
                    "intent": data.get("intent", "task_delegation"),
                }
            )
        elif event_type == "agent.message_handled":
            rows.append(
                {
                    "hop": data.get("hop", len(rows) + 1),
                    "sender": data.get("sender", "unknown"),
                    "recipient": data.get("agent_id", "unknown"),
                    "intent": data.get("intent", "handled"),
                }
            )
    return rows


def format_whiteboard_state(state: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Format whiteboard state entries for expandable JSON inspection."""
    formatted: dict[str, Any] = {}
    for key, entry in state.items():
        if isinstance(entry, dict):
            formatted[key] = {
                "version": entry.get("version", 1),
                "author": entry.get("author", "system"),
                "updated_at": entry.get("updated_at", ""),
                "value": entry.get("value"),
            }
        else:
            formatted[key] = entry
    return formatted


def evaluate_circuit_breaker_status(
    events: list[dict[str, Any]] | list[Any],
    max_hops: int = 5,
) -> dict[str, Any]:
    """Evaluate whether circuit breaker halted the session and compute current hop."""
    tripped = False
    halt_reason: str | None = None
    max_recorded_hop = 0

    for ev in events:
        event_type = (
            ev.event_type
            if hasattr(ev, "event_type")
            else (ev.get("event_type", "") if isinstance(ev, dict) else "")
        )
        data = (
            ev.data
            if hasattr(ev, "data")
            else (ev.get("data", {}) if isinstance(ev, dict) else {})
        )
        if event_type == "session.halted":
            tripped = True
            halt_reason = str(data.get("reason", "Hop limit exceeded"))
        elif event_type in ("message.delivered", "agent.message_handled"):
            hop_val = int(data.get("hop", 0))
            if hop_val > max_recorded_hop:
                max_recorded_hop = hop_val

    if max_recorded_hop >= max_hops and not tripped:
        tripped = True
        halt_reason = f"HopLimitExceeded: reached {max_recorded_hop} hops (max: {max_hops})"

    return {
        "tripped": tripped,
        "current_hop": max_recorded_hop,
        "max_hops": max_hops,
        "halt_reason": halt_reason,
        "color": "red" if tripped else "green",
    }


def format_metrics_summary(metrics: Any) -> dict[str, Any]:
    """Format ValidationMetrics or dictionary into a clean metrics mapping."""
    if hasattr(metrics, "model_dump"):
        raw = metrics.model_dump()
    elif isinstance(metrics, dict):
        raw = dict(metrics)
    else:
        return {}
    return {
        "alpha_precision": raw.get("alpha_precision", 0.0),
        "alpha_recall": raw.get("alpha_recall", 0.0),
        "anomalies_mitigated_fraction": raw.get("anomalies_mitigated_fraction", 0.0),
        "total_repairs": raw.get("total_repairs", 0),
        "total_hops": raw.get("total_hops", 0),
        "wall_time_seconds": raw.get("wall_time_seconds", 0.0),
        "passed_schema": raw.get("passed_schema", False),
        "final_report_status": raw.get("final_report_status", "unknown"),
    }


def format_spans_for_tree(spans: list[Any]) -> list[dict[str, Any]]:
    """Format spans into a nested tree structure suitable for UI presentation."""
    from uacp.observability.tracing import Span, build_span_hierarchy

    span_objs: list[Span] = []
    for item in spans:
        if isinstance(item, Span):
            span_objs.append(item)
        elif isinstance(item, dict):
            with contextlib.suppress(Exception):
                span_objs.append(Span.model_validate(item))

    roots = build_span_hierarchy(span_objs)

    def _transform(node: dict[str, Any]) -> dict[str, Any]:
        s: Span = node["span"]
        children = [_transform(c) for c in node["children"]]
        dur_str = f"{s.duration_ms:.2f} ms" if s.duration_ms is not None else "pending"
        status_icon = "🟢" if s.status == "ok" else "🔴"
        return {
            "span_id": s.span_id,
            "parent_id": s.parent_id,
            "name": s.name,
            "status": s.status,
            "status_icon": status_icon,
            "duration_ms": s.duration_ms,
            "title": f"{status_icon} {s.name} ({dur_str})",
            "error": s.error,
            "attributes": s.attributes,
            "children": children,
        }

    return [_transform(r) for r in roots]


def calculate_trace_summary(spans: list[Any]) -> dict[str, Any]:
    """Calculate summary statistics across a set of spans."""
    from uacp.observability.tracing import Span

    span_objs: list[Span] = []
    for item in spans:
        if isinstance(item, Span):
            span_objs.append(item)
        elif isinstance(item, dict):
            with contextlib.suppress(Exception):
                span_objs.append(Span.model_validate(item))

    error_count = sum(1 for s in span_objs if s.status == "error")
    ok_count = sum(1 for s in span_objs if s.status == "ok")
    by_name: dict[str, int] = {}
    total_dur_ms = 0.0
    for s in span_objs:
        by_name[s.name] = by_name.get(s.name, 0) + 1
        if s.duration_ms is not None:
            total_dur_ms += s.duration_ms

    return {
        "total_spans": len(span_objs),
        "error_count": error_count,
        "ok_count": ok_count,
        "total_duration_ms": round(total_dur_ms, 2),
        "spans_by_name": by_name,
    }


def format_quota_progress(reports: list[Any]) -> list[dict[str, Any]]:
    """Format QuotaReports for progress bar display in Streamlit."""
    formatted: list[dict[str, Any]] = []
    for rep in reports:
        if hasattr(rep, "model_dump"):
            d = rep.model_dump()
        elif isinstance(rep, dict):
            d = dict(rep)
        else:
            continue

        rpm_pct = float(d.get("rpm_percent", 0.0))
        tpm_pct = float(d.get("tpm_percent", 0.0))
        daily_pct = float(d.get("daily_percent", 0.0))
        is_warn = bool(d.get("is_warning", False))
        formatted.append(
            {
                "alias": d.get("alias", "unknown"),
                "provider": d.get("provider", "unknown"),
                "requests_used": d.get("requests_used", 0),
                "tokens_used": d.get("tokens_used", 0),
                "rpm_percent": min(100.0, rpm_pct),
                "tpm_percent": min(100.0, tpm_pct),
                "daily_percent": min(100.0, daily_pct),
                "is_warning": is_warn,
                "warnings": list(d.get("warnings", [])),
                "status_badge": "⚠️ Warning" if is_warn else "✅ Healthy",
            }
        )
    return formatted


# ── UI Presentation Helpers (Pure, HTML-Escaped, Unit-Testable) ──────────────

STAGE_STATUS_STYLES: dict[str, dict[str, str]] = {
    "pending": {
        "state": "pending",
        "label": "Pending",
        "color": "#64748B",
        "bg": "#F8FAFC",
        "border": "#CBD5E1",
        "badge_bg": "#F1F5F9",
        "icon": "○",
    },
    "running": {
        "state": "running",
        "label": "Running",
        "color": "#2563EB",
        "bg": "#EFF6FF",
        "border": "#BFDBFE",
        "badge_bg": "#DBEAFE",
        "icon": "●",
    },
    "complete": {
        "state": "complete",
        "label": "Completed",
        "color": "#059669",
        "bg": "#ECFDF5",
        "border": "#A7F3D0",
        "badge_bg": "#D1FAE5",
        "icon": "✓",
    },
    "failed": {
        "state": "failed",
        "label": "Failed",
        "color": "#DC2626",
        "bg": "#FEF2F2",
        "border": "#FECACA",
        "badge_bg": "#FEE2E2",
        "icon": "✕",
    },
    "halted": {
        "state": "halted",
        "label": "Halted",
        "color": "#DC2626",
        "bg": "#FEF2F2",
        "border": "#FECACA",
        "badge_bg": "#FEE2E2",
        "icon": "!",
    },
}

_STAGE_STATE_ALIASES: dict[str, str] = {
    "waiting": "pending",
    "completed": "complete",
    "error": "failed",
}


def get_stage_status_style(state: str) -> dict[str, str]:
    """Return semantic Light Slate & Indigo status styling metadata for a stage state."""
    normalized = _STAGE_STATE_ALIASES.get(state.strip().lower(), state.strip().lower())
    return dict(STAGE_STATUS_STYLES.get(normalized, STAGE_STATUS_STYLES["pending"]))


def build_stage_detail_text(stage: str, state: str, payload: Any = None) -> str:
    """Build a concise human-readable detail string for a pipeline stage status row."""
    normalized = _STAGE_STATE_ALIASES.get(state.strip().lower(), state.strip().lower())
    if normalized == "pending":
        return "Waiting to start"
    if normalized == "running":
        return "In progress..."
    if normalized in ("failed", "halted"):
        return str(payload) if payload else f"{stage} {normalized}"
    if stage == "Plan" and isinstance(payload, list):
        count = len(payload)
        return f"{count} subtask{'s' if count != 1 else ''} planned"
    if stage == "Assign" and isinstance(payload, list):
        count = len(payload)
        return f"{count} assignment{'s' if count != 1 else ''} negotiated"
    if stage == "Execute" and isinstance(payload, list):
        count = len(payload)
        return f"{count} subtask{'s' if count != 1 else ''} executed"
    if stage == "Merge":
        return "Merged output and metrics ready"
    return "Done"


def render_stage_status_html(stage: str, state: str, detail: str = "") -> str:
    """Render a semantic bordered status row card for Plan/Assign/Execute/Merge."""
    style = get_stage_status_style(state)
    safe_stage = html.escape(str(stage), quote=True)
    safe_label = html.escape(style["label"], quote=True)
    safe_icon = html.escape(style["icon"], quote=True)
    safe_detail = html.escape(str(detail), quote=True) if detail else ""
    detail_html = (
        f'<span style="color:#475569;font-size:0.84rem;font-weight:400;">{safe_detail}</span>'
        if safe_detail
        else ""
    )
    return (
        f'<div class="stage-status-card" data-stage="{safe_stage}" '
        f'data-state="{html.escape(style["state"], quote=True)}" '
        f'style="background:{style["bg"]};border:1px solid {style["border"]};'
        f'border-left:4px solid {style["color"]};border-radius:8px;padding:10px 14px;'
        f'margin-bottom:6px;display:flex;align-items:center;justify-content:space-between;'
        f'gap:12px;">'
        f'<div style="display:flex;align-items:center;gap:10px;min-width:0;flex-wrap:wrap;">'
        f'<span style="color:{style["color"]};font-weight:700;font-size:0.95rem;'
        f'line-height:1;">{safe_icon}</span>'
        f'<span style="color:#0F172A;font-weight:600;font-size:0.95rem;">{safe_stage}</span>'
        f"{detail_html}"
        f"</div>"
        f'<span style="background:{style["badge_bg"]};color:{style["color"]};'
        f'border:1px solid {style["border"]};border-radius:9999px;padding:2px 10px;'
        f'font-size:0.78rem;font-weight:600;white-space:nowrap;">{safe_label}</span>'
        f"</div>"
    )


def render_agent_card_html(agent: dict[str, Any]) -> str:
    """Render an escaped, bordered white sidebar card for a registered agent."""
    agent_id = html.escape(str(agent.get("agent_id", "unknown")), quote=True)
    alias = html.escape(str(agent.get("model_alias", "")), quote=True)
    model_id = html.escape(str(agent.get("model_id", "unconfigured")), quote=True)
    level = html.escape(str(agent.get("complexity_level", 1)), quote=True)
    load = html.escape(str(agent.get("current_load", 0)), quote=True)
    strengths_raw = agent.get("strengths") or []

    alias_badge = (
        f'<span style="background:#EFF6FF;color:#1D4ED8;border:1px solid #BFDBFE;'
        f'border-radius:9999px;padding:2px 8px;font-size:0.74rem;font-weight:600;'
        f'white-space:nowrap;">{alias}</span>'
        if alias
        else ""
    )

    if strengths_raw:
        strength_tags = "".join(
            f'<span style="background:#F1F5F9;color:#475569;border:1px solid #E2E8F0;'
            f'border-radius:5px;padding:1px 6px;font-size:0.72rem;font-weight:500;">'
            f"{html.escape(str(s), quote=True)}</span>"
            for s in strengths_raw
        )
    else:
        strength_tags = (
            '<span style="background:#F1F5F9;color:#64748B;border:1px solid #E2E8F0;'
            'border-radius:5px;padding:1px 6px;font-size:0.72rem;">none</span>'
        )

    return (
        '<div class="agent-card" style="background:#FFFFFF;border:1px solid #E2E8F0;'
        'border-radius:10px;padding:12px;margin-bottom:10px;'
        'box-shadow:0 1px 2px rgba(15,23,42,0.04);">'
        '<div style="display:flex;align-items:center;justify-content:space-between;'
        'gap:8px;margin-bottom:6px;">'
        f'<span style="font-weight:700;font-size:0.95rem;color:#0F172A;">{agent_id}</span>'
        f"{alias_badge}"
        "</div>"
        '<div class="agent-model-id" style="font-family:ui-monospace,SFMono-Regular,'
        "Menlo,Monaco,Consolas,monospace;font-size:0.78rem;color:#334155;"
        "background:#F1F5F9;border:1px solid #E2E8F0;border-radius:6px;padding:4px 8px;"
        'margin-bottom:8px;white-space:nowrap;overflow-x:auto;">'
        f"{model_id}"
        "</div>"
        '<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px;">'
        '<span style="background:#F8FAFC;color:#334155;border:1px solid #E2E8F0;'
        f'border-radius:6px;padding:2px 7px;font-size:0.76rem;font-weight:600;">'
        f"Level: {level} / 5</span>"
        '<span style="background:#F8FAFC;color:#334155;border:1px solid #E2E8F0;'
        f'border-radius:6px;padding:2px 7px;font-size:0.76rem;font-weight:600;">'
        f"Load: {load}</span>"
        "</div>"
        '<div style="display:flex;flex-wrap:wrap;gap:4px;">'
        f"{strength_tags}"
        "</div>"
        "</div>"
    )
