"""Benchmark metric models and calculation helpers."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml  # type: ignore[import-untyped]
from examples.data.make_ledger import find_anomalies_baseline
from pydantic import BaseModel, ConfigDict, Field

from uacp.agents.alpha_research import Finding
from uacp.protocol.capabilities import CapabilityRegistry
from uacp.runner.metrics import calculate_alpha_metrics, calculate_mitigation_fraction
from uacp.runner.task_division_runner import LLMCallUsage

_SECRET_PATTERNS = (
    re.compile(r"AIzaSy[A-Za-z0-9_\-]{10,}"),
    re.compile(r"gsk_[A-Za-z0-9_\-]{10,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{10,}", re.IGNORECASE),
)


def sanitize_error_reason(text: str) -> str:
    """Scrub any accidental API key or bearer token substrings from error text."""
    cleaned = text
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("***REDACTED***", cleaned)
    return cleaned


class ModelPricing(BaseModel):
    """Reference pay-as-you-go pricing per 1M tokens in USD (for comparison only)."""

    model_config = ConfigDict(frozen=True)

    input: float = Field(default=0.0, ge=0.0)
    output: float = Field(default=0.0, ge=0.0)


class ModelTokenSummary(BaseModel):
    """Aggregated token and call counts for one configured model alias."""

    model_config = ConfigDict(frozen=True)

    alias: str
    provider: str = ""
    model_id: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0


class BenchmarkRunMetrics(BaseModel):
    """Complete per-run metrics for single-agent or multi-agent benchmark execution."""

    model_config = ConfigDict(frozen=True)

    size: str
    repeat: int
    seed: int
    system: Literal["single_agent", "multi_agent"]
    wall_time_s: float = 0.0
    waited_s: float = 0.0
    active_time_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    repairs: int = 0
    per_model_tokens: dict[str, ModelTokenSummary] = Field(default_factory=dict)
    strong_model_alias: str = ""
    strong_model_tokens: int = 0
    strong_model_calls: int = 0
    estimated_cost_usd: float | None = None
    fast_model_offload_pct: float | None = None
    schema_ok: bool = False
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    fix_rate: float = 0.0
    hops: int | None = None
    subtask_count: int | None = None
    error_reason: str | None = None
    per_call_usage: list[LLMCallUsage] = Field(default_factory=list)


def find_benchmark_config_path(path: str | Path | None = None) -> Path:
    """Locate config/benchmark.yaml relative to cwd or repository root."""
    if path is not None:
        return Path(path)
    cwd_path = Path.cwd() / "config" / "benchmark.yaml"
    if cwd_path.is_file():
        return cwd_path
    current = Path(__file__).resolve().parent
    for _ in range(4):
        cand = current / "config" / "benchmark.yaml"
        if cand.is_file():
            return cand
        current = current.parent
    return cwd_path


def parse_reference_pricing(
    raw_mapping: Mapping[str, Any] | None,
) -> dict[str, ModelPricing]:
    """Parse a reference_pricing_per_1m_usd mapping into ModelPricing objects."""
    if not isinstance(raw_mapping, Mapping):
        return {}
    parsed: dict[str, ModelPricing] = {}
    for model_id, spec in raw_mapping.items():
        if isinstance(spec, ModelPricing):
            parsed[str(model_id)] = spec
        elif isinstance(spec, Mapping):
            parsed[str(model_id)] = ModelPricing(
                input=float(spec.get("input", 0.0)),
                output=float(spec.get("output", 0.0)),
            )
    return parsed


def load_reference_pricing(config_path: str | Path | None = None) -> dict[str, ModelPricing]:
    """Load reference_pricing_per_1m_usd from config/benchmark.yaml without hardcoding rates."""
    resolved = find_benchmark_config_path(config_path)
    if not resolved.is_file():
        return {}
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    return parse_reference_pricing(raw.get("reference_pricing_per_1m_usd"))


def resolve_model_pricing(
    model_id: str,
    pricing_map: Mapping[str, ModelPricing],
) -> tuple[ModelPricing, bool]:
    """Resolve pricing for a model ID, returning (pricing, is_known)."""
    if model_id and model_id != "default" and model_id in pricing_map:
        return pricing_map[model_id], True
    return pricing_map.get("default", ModelPricing()), False


def compute_estimated_cost_usd(
    per_model_tokens: Mapping[str, ModelTokenSummary],
    pricing_map: Mapping[str, ModelPricing],
    *,
    model_id_by_alias: Mapping[str, str] | None = None,
) -> float | None:
    """Compute equivalent pay-as-you-go USD cost from per-model input/output tokens.

    Returns None when per_model_tokens is empty, any used model ID is unlisted in
    pricing_map, or nonzero token counts lack an input/output split.
    """
    if not per_model_tokens:
        return None

    total_cost = 0.0
    for alias, summary in per_model_tokens.items():
        model_id = summary.model_id or (
            model_id_by_alias.get(alias, "") if model_id_by_alias else ""
        )
        pricing, is_known = resolve_model_pricing(model_id, pricing_map)
        if not is_known:
            return None
        if summary.input_tokens == 0 and summary.output_tokens == 0 and summary.total_tokens > 0:
            return None
        total_cost += (
            (summary.input_tokens * pricing.input) + (summary.output_tokens * pricing.output)
        ) / 1_000_000.0
    return round(total_cost, 8)


def compute_fast_model_offload_pct(
    *,
    total_tokens: int,
    strong_model_tokens: int,
    per_model_tokens: Mapping[str, ModelTokenSummary] | None = None,
    strong_model_alias: str = "",
) -> float | None:
    """Compute percentage of total_tokens handled by models other than strong_model_alias."""
    if total_tokens <= 0:
        return None
    if per_model_tokens and strong_model_alias:
        offloaded = sum(
            summary.total_tokens
            for alias, summary in per_model_tokens.items()
            if alias != strong_model_alias
        )
    elif strong_model_alias or strong_model_tokens > 0:
        offloaded = max(0, total_tokens - strong_model_tokens)
    else:
        return None
    pct = max(0.0, min(100.0, (float(offloaded) / float(total_tokens)) * 100.0))
    return round(pct, 4)


def enrich_run_metrics(
    run: BenchmarkRunMetrics,
    *,
    pricing_map: Mapping[str, ModelPricing],
    model_id_by_alias: Mapping[str, str] | None = None,
    default_strong_alias: str = "",
) -> BenchmarkRunMetrics:
    """Backfill estimated_cost_usd and fast_model_offload_pct if missing on a saved run."""
    updates: dict[str, Any] = {}
    strong_alias = run.strong_model_alias or default_strong_alias
    if run.estimated_cost_usd is None:
        cost = compute_estimated_cost_usd(
            run.per_model_tokens,
            pricing_map,
            model_id_by_alias=model_id_by_alias,
        )
        if cost is not None:
            updates["estimated_cost_usd"] = cost
    if run.fast_model_offload_pct is None:
        offload = compute_fast_model_offload_pct(
            total_tokens=run.total_tokens,
            strong_model_tokens=run.strong_model_tokens,
            per_model_tokens=run.per_model_tokens,
            strong_model_alias=strong_alias,
        )
        if offload is not None:
            updates["fast_model_offload_pct"] = offload
    if not updates:
        return run
    return run.model_copy(update=updates)


def resolve_strongest_alias(
    registry: CapabilityRegistry,
    agent_aliases: dict[str, str],
) -> str:
    """Return the model alias of the agent with the highest complexity_level in registry."""
    best_agent_id: str | None = None
    best_level = -1

    for agent_id in agent_aliases:
        card = registry.get(agent_id)
        if card is None or not registry.is_alive(agent_id):
            continue
        max_cap_level = max((cap.complexity_level for cap in card.capabilities), default=0)
        if max_cap_level > best_level:
            best_level = max_cap_level
            best_agent_id = agent_id

    if best_agent_id is None:
        raise ValueError("No alive registered agent with capabilities found in registry.")
    return agent_aliases[best_agent_id]


def compute_active_time(wall_time_s: float, waited_s: float) -> float:
    """Compute active execution time excluding quota-guard and backoff sleep waits."""
    return round(max(0.0, wall_time_s - max(0.0, waited_s)), 6)


def compute_detection_metrics(
    findings: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
) -> tuple[float, float, float]:
    """Compute (precision, recall, f1) of detected anomalies against ground truth."""
    findings_items: list[Finding | dict[str, Any]] = list(findings)
    precision, recall = calculate_alpha_metrics(findings_items, ground_truth)
    f1 = (
        round((2.0 * precision * recall) / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


def compute_fix_rate(
    initial_ledger: list[dict[str, Any]],
    corrected_ledger: list[dict[str, Any]] | None = None,
    *,
    remaining_anomalies_count: int | None = None,
) -> float:
    """Compute fraction of baseline-detected anomalies eliminated after remediation."""
    if corrected_ledger is not None:
        fraction, _, _ = calculate_mitigation_fraction(initial_ledger, corrected_ledger)
        return fraction

    try:
        initial_anomalies = find_anomalies_baseline(initial_ledger)
    except Exception:
        initial_anomalies = []

    init_count = len(initial_anomalies)
    if init_count == 0:
        return 1.0
    if remaining_anomalies_count is None:
        return 0.0

    mitigated = max(0, init_count - max(0, remaining_anomalies_count))
    return round(float(mitigated) / init_count, 4)


def aggregate_call_usage(
    calls: list[LLMCallUsage],
    strong_model_alias: str,
) -> tuple[int, int, int, int, dict[str, ModelTokenSummary], int, int]:
    """Aggregate per-call usage into totals, per-model breakdown, and strong-model usage."""
    total_in = 0
    total_out = 0
    total_calls = len(calls)
    by_alias: dict[str, dict[str, Any]] = {}

    for call in calls:
        total_in += call.input_tokens
        total_out += call.output_tokens
        entry = by_alias.setdefault(
            call.alias,
            {
                "alias": call.alias,
                "provider": call.provider,
                "model_id": call.model_id,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "llm_calls": 0,
            },
        )
        entry["input_tokens"] += call.input_tokens
        entry["output_tokens"] += call.output_tokens
        entry["total_tokens"] += call.input_tokens + call.output_tokens
        entry["llm_calls"] += 1

    per_model = {alias: ModelTokenSummary(**vals) for alias, vals in by_alias.items()}
    strong_summary = per_model.get(strong_model_alias)
    strong_tokens = strong_summary.total_tokens if strong_summary is not None else 0
    strong_calls = strong_summary.llm_calls if strong_summary is not None else 0

    return (
        total_in,
        total_out,
        total_in + total_out,
        total_calls,
        per_model,
        strong_tokens,
        strong_calls,
    )


def build_run_metrics(
    *,
    size: str,
    repeat: int,
    seed: int,
    system: Literal["single_agent", "multi_agent"],
    wall_time_s: float,
    waited_s: float,
    calls: list[LLMCallUsage],
    strong_model_alias: str,
    repairs: int,
    schema_ok: bool,
    findings: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    initial_ledger: list[dict[str, Any]],
    corrected_ledger: list[dict[str, Any]] | None = None,
    remaining_anomalies_count: int | None = None,
    hops: int | None = None,
    subtask_count: int | None = None,
    error_reason: str | None = None,
    reference_pricing_per_1m_usd: Mapping[str, ModelPricing | Mapping[str, Any]] | None = None,
    model_id_by_alias: Mapping[str, str] | None = None,
) -> BenchmarkRunMetrics:
    """Construct a complete BenchmarkRunMetrics object from raw run artifacts."""
    in_tok, out_tok, tot_tok, llm_calls, per_model, strong_tok, strong_calls = (
        aggregate_call_usage(calls, strong_model_alias)
    )
    pricing_map = (
        parse_reference_pricing(reference_pricing_per_1m_usd)
        if reference_pricing_per_1m_usd is not None
        else load_reference_pricing()
    )
    estimated_cost_usd = compute_estimated_cost_usd(
        per_model,
        pricing_map,
        model_id_by_alias=model_id_by_alias,
    )
    fast_model_offload_pct = compute_fast_model_offload_pct(
        total_tokens=tot_tok,
        strong_model_tokens=strong_tok,
        per_model_tokens=per_model,
        strong_model_alias=strong_model_alias,
    )
    precision, recall, f1 = compute_detection_metrics(findings, ground_truth)
    fix_rate = compute_fix_rate(
        initial_ledger,
        corrected_ledger,
        remaining_anomalies_count=remaining_anomalies_count,
    )
    active_time_s = compute_active_time(wall_time_s, waited_s)
    cleaned_error = sanitize_error_reason(error_reason) if error_reason else None

    return BenchmarkRunMetrics(
        size=size,
        repeat=repeat,
        seed=seed,
        system=system,
        wall_time_s=round(max(0.0, wall_time_s), 6),
        waited_s=round(max(0.0, waited_s), 6),
        active_time_s=active_time_s,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=tot_tok,
        llm_calls=llm_calls,
        repairs=repairs,
        per_model_tokens=per_model,
        strong_model_alias=strong_model_alias,
        strong_model_tokens=strong_tok,
        strong_model_calls=strong_calls,
        estimated_cost_usd=estimated_cost_usd,
        fast_model_offload_pct=fast_model_offload_pct,
        schema_ok=schema_ok,
        precision=precision,
        recall=recall,
        f1=f1,
        fix_rate=fix_rate,
        hops=hops,
        subtask_count=subtask_count,
        error_reason=cleaned_error,
        per_call_usage=list(calls),
    )
