"""Benchmark suite runner orchestrating single-agent and multi-agent evaluations."""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from examples.data.make_ledger import (
    find_anomalies_baseline,
    generate_clean_ledger,
    seed_anomalies,
)
from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table

from uacp.adapters.base import Adapter, AdapterCapabilities
from uacp.adapters.fake_adapter import FakeAdapter
from uacp.adapters.registry import load_models_config
from uacp.agents.alpha_research import chunk_ledger
from uacp.benchmark.baseline import run_single_agent_benchmark
from uacp.benchmark.metrics import (
    BenchmarkRunMetrics,
    ModelPricing,
    build_run_metrics,
    enrich_run_metrics,
    find_benchmark_config_path,
    parse_reference_pricing,
    resolve_strongest_alias,
    sanitize_error_reason,
)
from uacp.runner.metrics import validate_final_report_schema
from uacp.runner.task_division_runner import (
    DEFAULT_ALPHA_WORKER_OUTPUT_2,
    DEFAULT_DECOMPOSITION_OUTPUT,
    CallBudgetTracker,
    default_task_division_registry,
    run_task_division_for_benchmark,
)

DRY_RUN_BANNER = "DRY RUN - NOT REAL RESULTS"


class SizePreset(BaseModel):
    """Named ledger preset mapping to make_ledger parameters."""

    model_config = ConfigDict(frozen=True)

    batches: int = Field(..., ge=1)
    entries_per_batch: int = Field(..., ge=2)
    description: str = ""


class BenchmarkConfig(BaseModel):
    """Configuration loaded from config/benchmark.yaml."""

    model_config = ConfigDict(extra="ignore")

    task_description: str
    alpha_alias: str = "alpha_default"
    beta_alias: str = "beta_default"
    planner_alias: str = "beta_default"
    single_alias: str | None = None
    repeats: int = Field(default=3, ge=1)
    base_seed: int = 42
    alpha_chunk_size: int = Field(default=20, ge=1)
    alpha_max_llm_calls: int = Field(default=10, ge=1)
    max_hops: int = Field(default=10, ge=1)
    sandbox_timeout_s: float = Field(default=10.0, gt=0.0)
    chars_per_token: int = Field(default=4, ge=1)
    reference_pricing_per_1m_usd: dict[str, ModelPricing] = Field(default_factory=dict)
    sizes: dict[str, SizePreset]


class ModelMetadata(BaseModel):
    """Non-secret model metadata recorded with benchmark results."""

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    alias: str
    provider: str
    model_id: str
    max_context: int | None = None


class SizeCallEstimate(BaseModel):
    """Estimated call breakdown for a single dataset size preset."""

    model_config = ConfigDict(frozen=True)

    size: str
    batches: int
    entries_per_batch: int
    total_entries: int
    alpha_chunks: int
    expected_calls_per_repeat: int
    max_calls_per_repeat: int
    expected_total_calls: int
    max_total_calls: int
    expected_strong_calls_per_repeat: int = 0
    max_strong_calls_per_repeat: int = 0
    expected_strong_total_calls: int = 0
    max_strong_total_calls: int = 0


class CallEstimate(BaseModel):
    """Total expected and worst-case LLM call estimate prior to running."""

    model_config = ConfigDict(frozen=True)

    sizes: list[str]
    repeats: int
    planner_alias: str = "beta_default"
    expected_total_calls: int
    max_total_calls: int
    expected_strong_total_calls: int = 0
    max_strong_total_calls: int = 0
    per_size: list[SizeCallEstimate]


class BenchmarkResultsBundle(BaseModel):
    """Serializable benchmark output payload containing every run and metadata (no secrets)."""

    model_config = ConfigDict(extra="ignore")

    timestamp_utc: str
    is_dry_run: bool = False
    banner: str = ""
    artifact_file: str = ""
    sizes: list[str]
    repeats: int
    single_alias: str
    alpha_alias: str
    beta_alias: str
    planner_alias: str = "beta_default"
    models: dict[str, ModelMetadata] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    call_estimate: CallEstimate | None = None
    max_calls_limit: int | None = None
    stopped_early: bool = False
    runs: list[BenchmarkRunMetrics] = Field(default_factory=list)


def _find_benchmark_config_path(path: str | Path | None = None) -> Path:
    """Locate config/benchmark.yaml relative to cwd or repository root."""
    return find_benchmark_config_path(path)


def load_benchmark_config(path: str | Path | None = None) -> BenchmarkConfig:
    """Load benchmark configuration presets and defaults from YAML."""
    config_path = _find_benchmark_config_path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Benchmark config file not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    models_raw = raw.get("models") or {}
    defaults_raw = raw.get("defaults") or {}
    sizes_raw = raw.get("sizes") or {}
    pricing_map = parse_reference_pricing(raw.get("reference_pricing_per_1m_usd"))

    sizes = {
        name: SizePreset(**spec)
        for name, spec in sizes_raw.items()
        if isinstance(spec, dict)
    }
    return BenchmarkConfig(
        task_description=str(raw.get("task_description", "")).strip(),
        alpha_alias=str(models_raw.get("alpha_alias", "alpha_default")),
        beta_alias=str(models_raw.get("beta_alias", "beta_default")),
        planner_alias=str(models_raw.get("planner_alias") or "beta_default"),
        single_alias=models_raw.get("single_alias"),
        repeats=int(defaults_raw.get("repeats", 3)),
        base_seed=int(defaults_raw.get("base_seed", 42)),
        alpha_chunk_size=int(defaults_raw.get("alpha_chunk_size", 20)),
        alpha_max_llm_calls=int(defaults_raw.get("alpha_max_llm_calls", 10)),
        max_hops=int(defaults_raw.get("max_hops", 10)),
        sandbox_timeout_s=float(defaults_raw.get("sandbox_timeout_s", 10.0)),
        chars_per_token=int(defaults_raw.get("chars_per_token", 4)),
        reference_pricing_per_1m_usd=pricing_map,
        sizes=sizes,
    )


def estimate_max_calls(
    config: BenchmarkConfig,
    sizes: list[str],
    repeats: int,
) -> CallEstimate:
    """Estimate expected and worst-case maximum LLM calls across selected sizes and repeats.

    Per repeat:
      - Single-agent: expected 1 call; max 6 calls (initial + 2 schema repairs, plus up to 1
        code repair + 2 schema repairs).
      - Multi-agent: expected = 1 planner (on planner_alias) + chunks + 1 beta + 1 attestation;
        max = 3 planner + min(chunks * 3, alpha_max_llm_calls) + 6 beta + 3 attestation.
    """
    per_size: list[SizeCallEstimate] = []
    expected_total = 0
    max_total = 0
    expected_strong_total = 0
    max_strong_total = 0

    single_is_strong = config.single_alias is None or config.single_alias == config.alpha_alias
    planner_is_strong = config.planner_alias == config.alpha_alias

    for size_name in sizes:
        if size_name not in config.sizes:
            available = ", ".join(config.sizes.keys())
            raise KeyError(f"Unknown dataset size '{size_name}'. Available: {available}")
        preset = config.sizes[size_name]
        chunks_per_batch = math.ceil(preset.entries_per_batch / max(1, config.alpha_chunk_size))
        total_chunks = preset.batches * chunks_per_batch

        expected_single = 1
        max_single = 6  # initial (+2 schema repairs) + code repair (+2 schema repairs)

        expected_multi = 1 + total_chunks + 1 + 1  # planner + alpha chunks + beta + worker/attest
        alpha_max_with_repairs = min(total_chunks * 3, config.alpha_max_llm_calls)
        max_multi = 3 + alpha_max_with_repairs + 6 + 3

        exp_strong_single = expected_single if single_is_strong else 0
        max_strong_single = max_single if single_is_strong else 0
        exp_strong_multi = total_chunks + 1 + (1 if planner_is_strong else 0)
        max_strong_multi = alpha_max_with_repairs + 3 + (3 if planner_is_strong else 0)

        exp_repeat = expected_single + expected_multi
        max_repeat = max_single + max_multi
        exp_strong_repeat = exp_strong_single + exp_strong_multi
        max_strong_repeat = max_strong_single + max_strong_multi

        exp_size_total = exp_repeat * repeats
        max_size_total = max_repeat * repeats
        exp_strong_size_total = exp_strong_repeat * repeats
        max_strong_size_total = max_strong_repeat * repeats

        expected_total += exp_size_total
        max_total += max_size_total
        expected_strong_total += exp_strong_size_total
        max_strong_total += max_strong_size_total

        per_size.append(
            SizeCallEstimate(
                size=size_name,
                batches=preset.batches,
                entries_per_batch=preset.entries_per_batch,
                total_entries=preset.batches * preset.entries_per_batch,
                alpha_chunks=total_chunks,
                expected_calls_per_repeat=exp_repeat,
                max_calls_per_repeat=max_repeat,
                expected_total_calls=exp_size_total,
                max_total_calls=max_size_total,
                expected_strong_calls_per_repeat=exp_strong_repeat,
                max_strong_calls_per_repeat=max_strong_repeat,
                expected_strong_total_calls=exp_strong_size_total,
                max_strong_total_calls=max_strong_size_total,
            )
        )

    return CallEstimate(
        sizes=list(sizes),
        repeats=repeats,
        planner_alias=config.planner_alias,
        expected_total_calls=expected_total,
        max_total_calls=max_total,
        expected_strong_total_calls=expected_strong_total,
        max_strong_total_calls=max_strong_total,
        per_size=per_size,
    )


def _dry_run_mitigator_code() -> str:
    """Deterministic Python remediation function used only inside FakeAdapter dry-run scripts."""
    return (
        "def mitigate(ledger: list[dict]) -> tuple[list[dict], list[dict]]:\n"
        "    changes = []\n"
        "    seen = set()\n"
        "    deduped = []\n"
        "    for tx in ledger:\n"
        "        tx_copy = dict(tx)\n"
        "        if tx_copy['id'] in seen:\n"
        "            changes.append({'action': 'remove_duplicate', 'id': tx_copy['id']})\n"
        "        else:\n"
        "            seen.add(tx_copy['id'])\n"
        "            deduped.append(tx_copy)\n"
        "    by_id = {tx['id']: tx for tx in deduped}\n"
        "    corrected = []\n"
        "    for tx in deduped:\n"
        "        cid = tx.get('counterpart_id', '')\n"
        "        if cid not in by_id:\n"
        "            changes.append({'action': 'drop_orphan', 'id': tx['id']})\n"
        "            continue\n"
        "        cp = by_id[cid]\n"
        "        if (\n"
        "            tx['debit'] == 0 and tx['credit'] > 0\n"
        "            and cp['debit'] == 0 and cp['credit'] > 0\n"
        "        ):\n"
        "            if tx['id'] < cp['id']:\n"
        "                tx['debit'] = tx['credit']\n"
        "                tx['credit'] = 0.0\n"
        "                changes.append({'action': 'fix_sign_flip', 'id': tx['id']})\n"
        "        if (\n"
        "            tx['credit'] > 0 and cp['debit'] > 0\n"
        "            and abs(tx['credit'] - cp['debit']) > 1e-4\n"
        "        ):\n"
        "            tx['credit'] = cp['debit']\n"
        "            changes.append({'action': 'fix_rounding_drift', 'id': tx['id']})\n"
        "        corrected.append(tx)\n"
        "    return corrected, changes\n"
    )


def _build_dry_run_adapters(
    ledger: list[dict[str, Any]],
    chunk_size: int,
    *,
    planner_target: str = "beta",
) -> tuple[Adapter, Adapter, Adapter]:
    """Create deterministic FakeAdapters for testing the entire benchmark pipeline offline."""
    baseline_anomalies = find_anomalies_baseline(ledger)
    chunks = chunk_ledger(ledger, chunk_size=chunk_size)
    mitigate_code = _dry_run_mitigator_code()
    caps = AdapterCapabilities(
        supports_native_schema=True,
        supports_system_role=True,
        max_context=131072,
    )

    single_reply = {
        "anomalies": [
            {
                "id": a["id"],
                "batch": a["batch"],
                "delta": float(a.get("delta", 0.0)),
                "type": a["type"],
                "evidence": f"Dry-run scripted detection for {a['id']}",
            }
            for a in baseline_anomalies
        ],
        "python_code": mitigate_code,
        "rationale": (
            "Dry-run scripted remediation fixing duplicates, orphans, sign flips, and drift."
        ),
        "risks": ["DRY RUN - NOT REAL RESULTS"],
    }
    single_adapter = FakeAdapter(
        script=[single_reply],
        name="fake",
        model_id="fake-echo-v1",
        capabilities=caps,
    )

    alpha_script: list[str | dict[str, Any] | Exception] = []
    if planner_target == "alpha":
        alpha_script.append(DEFAULT_DECOMPOSITION_OUTPUT)
    for batch_name, chunk in chunks:
        chunk_ids = {entry["id"] for entry in chunk}
        chunk_anoms = [
            {
                "id": a["id"],
                "batch": a["batch"],
                "delta": float(a.get("delta", 0.0)),
                "type": a["type"],
                "evidence": f"Dry-run chunk {batch_name} detection for {a['id']}",
            }
            for a in baseline_anomalies
            if a["id"] in chunk_ids and a["batch"] == batch_name
        ]
        alpha_script.append({"audit_complete": True, "anomalies": chunk_anoms})
    alpha_script.append(DEFAULT_ALPHA_WORKER_OUTPUT_2)

    alpha_adapter = FakeAdapter(
        script=alpha_script,
        name="fake",
        model_id="fake-echo-v1",
        capabilities=caps,
    )

    beta_reply = {
        "python_code": mitigate_code,
        "rationale": "Dry-run scripted Beta remediation.",
        "risks": ["DRY RUN - NOT REAL RESULTS"],
    }
    beta_script: list[str | dict[str, Any] | Exception] = []
    if planner_target == "beta":
        beta_script.append(DEFAULT_DECOMPOSITION_OUTPUT)
    beta_script.append(beta_reply)
    beta_adapter = FakeAdapter(
        script=beta_script,
        name="fake",
        model_id="fake-echo-v1",
        capabilities=caps,
    )

    return single_adapter, alpha_adapter, beta_adapter


def _collect_model_metadata(
    aliases: list[str],
    *,
    dry_run: bool,
) -> dict[str, ModelMetadata]:
    """Gather non-secret provider and model names for the configured aliases."""
    if dry_run:
        return {
            alias: ModelMetadata(
                alias=alias,
                provider="fake",
                model_id="fake-echo-v1",
                max_context=131072,
            )
            for alias in dict.fromkeys(aliases)
        }

    configs = load_models_config()
    metadata: dict[str, ModelMetadata] = {}
    for alias in dict.fromkeys(aliases):
        cfg = configs.get(alias)
        if cfg is not None:
            metadata[alias] = ModelMetadata(
                alias=alias,
                provider=cfg.provider,
                model_id=cfg.model_id,
                max_context=cfg.capabilities.max_context,
            )
        else:
            metadata[alias] = ModelMetadata(
                alias=alias,
                provider="unknown",
                model_id="unknown",
                max_context=None,
            )
    return metadata


def _scrub_secrets(obj: Any) -> Any:
    """Recursively ensure no secret/API key values are present in saved JSON objects."""
    if isinstance(obj, dict):
        return {
            k: ("***REDACTED***" if "api_key" in str(k).lower() else _scrub_secrets(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_scrub_secrets(v) for v in obj]
    if isinstance(obj, str):
        return sanitize_error_reason(obj)
    return obj


def _unique_timestamped_path(output_dir: Path, prefix: str, timestamp: str) -> Path:
    """Create a collision-free timestamped JSON path inside output_dir."""
    candidate = output_dir / f"{prefix}_{timestamp}.json"
    counter = 1
    while candidate.exists():
        candidate = output_dir / f"{prefix}_{timestamp}_{counter}.json"
        counter += 1
    return candidate


def save_benchmark_results(
    bundle: BenchmarkResultsBundle,
    *,
    output_dir: str | Path = "results",
    console: Console | None = None,
) -> tuple[Path, Path, Path]:
    """Save benchmark results to a timestamped copy and update latest pointer + summary JSON.

    Never overwrites an existing file silently: writes a unique timestamped JSON file,
    archives any unarchived prior latest JSON file if present, updates a latest pointer JSON,
    and refreshes the canonical latest results file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_file_str = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")

    if bundle.is_dry_run:
        ts_prefix = "DRYRUN_benchmark_results"
        canonical_name = "DRYRUN_benchmark_results.json"
        pointer_name = "DRYRUN_latest.json"
    else:
        ts_prefix = "benchmark_results"
        canonical_name = "benchmark_results.json"
        pointer_name = "latest.json"

    timestamped_path = _unique_timestamped_path(out_dir, ts_prefix, ts_file_str)
    canonical_path = out_dir / canonical_name
    pointer_path = out_dir / pointer_name

    # Archive pre-existing canonical file if its timestamped copy is not already saved
    if canonical_path.is_file():
        archived_copy = None
        try:
            existing_raw = json.loads(canonical_path.read_text(encoding="utf-8"))
            existing_artifact = existing_raw.get("artifact_file")
            if (
                isinstance(existing_artifact, str)
                and existing_artifact
                and (out_dir / existing_artifact).is_file()
            ):
                archived_copy = out_dir / existing_artifact
        except Exception:
            existing_raw = None

        if archived_copy is None:
            backup_path = _unique_timestamped_path(out_dir, f"{ts_prefix}_backup", ts_file_str)
            shutil.copy2(canonical_path, backup_path)
            if console is not None:
                console.print(
                    f"[dim]Archived previous {canonical_name} -> {backup_path.name}[/dim]"
                )

    payload_bundle = bundle.model_copy(update={"artifact_file": timestamped_path.name})
    clean_payload = _scrub_secrets(payload_bundle.model_dump(mode="json"))
    serialized = json.dumps(clean_payload, indent=2)

    timestamped_path.write_text(serialized, encoding="utf-8")
    canonical_path.write_text(serialized, encoding="utf-8")

    pointer_payload = {
        "latest": str(timestamped_path),
        "latest_filename": timestamped_path.name,
        "canonical_filename": canonical_path.name,
        "is_dry_run": bundle.is_dry_run,
        "updated_at": bundle.timestamp_utc,
    }
    pointer_path.write_text(json.dumps(pointer_payload, indent=2), encoding="utf-8")

    if console is not None:
        console.print(
            f"[green]Saved benchmark results -> {timestamped_path} "
            f"(latest pointer: {pointer_path.name}, canonical: {canonical_path.name})[/green]"
        )

    return timestamped_path, canonical_path, pointer_path


def _print_call_estimate(
    estimate: CallEstimate,
    *,
    single_alias: str,
    alpha_alias: str,
    beta_alias: str,
    planner_alias: str,
    models: dict[str, ModelMetadata],
    max_calls: int | None,
    console: Console,
) -> None:
    """Print planned LLM call estimate and model aliases (no secrets) before a live run."""
    table = Table(title="Planned Live Benchmark Call Estimate", header_style="bold cyan")
    table.add_column("Size", style="bold white")
    table.add_column("Batches x Entries", justify="right")
    table.add_column("Alpha Chunks", justify="right")
    table.add_column("Expected Calls", justify="right", style="cyan")
    table.add_column("Max Calls (Worst Case)", justify="right", style="yellow")
    table.add_column("Expected Strong Calls", justify="right", style="green")

    for row in estimate.per_size:
        table.add_row(
            row.size,
            f"{row.batches} x {row.entries_per_batch} ({row.total_entries})",
            str(row.alpha_chunks),
            str(row.expected_total_calls),
            str(row.max_total_calls),
            str(row.expected_strong_total_calls),
        )

    console.print(table)

    def _fmt_model(alias: str) -> str:
        meta = models.get(alias)
        if meta is None:
            return alias
        return f"{alias} ({meta.provider}: {meta.model_id})"

    max_cap_line = (
        f"\n• Max Calls Cap (--max-calls): [bold red]{max_calls}[/bold red]"
        if max_calls is not None
        else ""
    )
    console.print(
        Panel(
            f"[bold yellow]LIVE BENCHMARK QUOTA CONFIRMATION[/bold yellow]\n"
            f"• Single-Agent Model:  [bold cyan]{_fmt_model(single_alias)}[/bold cyan]\n"
            f"• Multi-Agent Planner: [bold cyan]{_fmt_model(planner_alias)}[/bold cyan]\n"
            f"• Multi-Agent Alpha:   [bold cyan]{_fmt_model(alpha_alias)}[/bold cyan]\n"
            f"• Multi-Agent Beta:    [bold cyan]{_fmt_model(beta_alias)}[/bold cyan]\n"
            f"• Repeats per size:    [bold white]{estimate.repeats}[/bold white]\n"
            f"• Expected LLM calls:  [bold white]{estimate.expected_total_calls}[/bold white] "
            f"(strong-model expected: {estimate.expected_strong_total_calls})\n"
            f"• Estimated MAX calls: [bold yellow]{estimate.max_total_calls}[/bold yellow] "
            f"(strong-model max: {estimate.max_strong_total_calls})"
            f"{max_cap_line}",
            border_style="yellow",
            title="Pre-Flight Call Estimate",
        )
    )


async def run_benchmark(
    *,
    sizes: list[str] | None = None,
    repeats: int | None = None,
    single_alias: str | None = None,
    alpha_alias: str | None = None,
    beta_alias: str | None = None,
    planner_alias: str | None = None,
    yes: bool = False,
    max_calls: int | None = None,
    dry_run: bool = False,
    config_path: str | Path | None = None,
    output_dir: str | Path = "results",
    console: Console | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[int, BenchmarkResultsBundle | None]:
    """Execute single-agent vs multi-agent benchmark across sizes and repeats."""
    c = console or Console()
    cfg = load_benchmark_config(config_path)

    selected_sizes = sizes if sizes else list(cfg.sizes.keys())
    selected_repeats = repeats if repeats is not None else cfg.repeats
    resolved_alpha = alpha_alias or cfg.alpha_alias
    resolved_beta = beta_alias or cfg.beta_alias
    resolved_planner = planner_alias or cfg.planner_alias

    registry, agent_aliases = default_task_division_registry(
        alpha_alias=resolved_alpha,
        beta_alias=resolved_beta,
    )
    strong_alias = resolve_strongest_alias(registry, agent_aliases)
    resolved_single = single_alias or cfg.single_alias or strong_alias

    est_cfg = cfg.model_copy(
        update={
            "alpha_alias": resolved_alpha,
            "beta_alias": resolved_beta,
            "planner_alias": resolved_planner,
            "single_alias": resolved_single,
        }
    )
    estimate = estimate_max_calls(est_cfg, selected_sizes, selected_repeats)
    models_meta = _collect_model_metadata(
        [resolved_single, resolved_alpha, resolved_beta, resolved_planner],
        dry_run=dry_run,
    )
    model_id_by_alias = {alias: meta.model_id for alias, meta in models_meta.items()}

    if dry_run:
        c.print(
            Panel(
                f"[bold magenta]{DRY_RUN_BANNER}[/bold magenta]\n"
                "Using FakeAdapter only — zero external API calls will be made.\n"
                f"Estimated calls if run live: expected={estimate.expected_total_calls}, "
                f"max={estimate.max_total_calls} "
                f"(planner_alias={resolved_planner}).",
                border_style="magenta",
                title=DRY_RUN_BANNER,
            )
        )
    else:
        _print_call_estimate(
            estimate,
            single_alias=resolved_single,
            alpha_alias=resolved_alpha,
            beta_alias=resolved_beta,
            planner_alias=resolved_planner,
            models=models_meta,
            max_calls=max_calls,
            console=c,
        )
        if not yes:
            if not sys.stdin.isatty():
                c.print(
                    "[bold red]Non-interactive terminal detected without --yes. "
                    "Aborting live benchmark.[/bold red]"
                )
                return 1, None
            if not Confirm.ask("Proceed with live benchmark LLM calls?", console=c):
                c.print("[yellow]Benchmark cancelled by user.[/yellow]")
                return 1, None

    budget = CallBudgetTracker(max_calls=max_calls)
    all_runs: list[BenchmarkRunMetrics] = []
    stopped_early = False

    for size_name in selected_sizes:
        preset = cfg.sizes[size_name]
        for rep_idx in range(1, selected_repeats + 1):
            seed = cfg.base_seed + (rep_idx - 1)
            clean_ledger = generate_clean_ledger(
                batches=preset.batches,
                entries_per_batch=preset.entries_per_batch,
                seed=seed,
            )
            ledger, ground_truth = seed_anomalies(clean_ledger, seed=seed)

            if max_calls is not None and budget.calls_made >= max_calls:
                stopped_early = True
                break

            single_override: Adapter | None = None
            alpha_override: Adapter | None = None
            beta_override: Adapter | None = None
            planner_override: Adapter | None = None
            if dry_run:
                if resolved_planner == resolved_beta:
                    planner_target = "beta"
                elif resolved_planner == resolved_alpha:
                    planner_target = "alpha"
                else:
                    planner_target = "separate"
                single_override, alpha_override, beta_override = _build_dry_run_adapters(
                    ledger,
                    chunk_size=cfg.alpha_chunk_size,
                    planner_target=planner_target,
                )
                if planner_target == "separate":
                    planner_override = FakeAdapter(
                        script=[DEFAULT_DECOMPOSITION_OUTPUT],
                        name="fake",
                        model_id="fake-echo-v1",
                        capabilities=AdapterCapabilities(
                            supports_native_schema=True,
                            supports_system_role=True,
                            max_context=131072,
                        ),
                    )

            c.print(
                f"[cyan]Running size='{size_name}' repeat={rep_idx}/{selected_repeats} "
                f"(seed={seed}, entries={len(ledger)}) — single_agent...[/cyan]"
            )
            single_metrics = await run_single_agent_benchmark(
                task_description=cfg.task_description,
                ledger=ledger,
                ground_truth=ground_truth,
                size=size_name,
                repeat=rep_idx,
                seed=seed,
                single_alias=resolved_single,
                alpha_alias=resolved_alpha,
                beta_alias=resolved_beta,
                adapter_override=single_override,
                sandbox_timeout_s=cfg.sandbox_timeout_s,
                chars_per_token=cfg.chars_per_token,
                budget=budget,
                clock=clock,
            )
            single_metrics = enrich_run_metrics(
                single_metrics,
                pricing_map=cfg.reference_pricing_per_1m_usd,
                model_id_by_alias=model_id_by_alias,
                default_strong_alias=strong_alias,
            )
            all_runs.append(single_metrics)

            if budget.limit_reached or (max_calls is not None and budget.calls_made >= max_calls):
                stopped_early = True
                c.print(
                    f"[yellow]Stopped safely at --max-calls={max_calls} "
                    f"(calls made: {budget.calls_made}).[/yellow]"
                )
                break

            c.print(
                f"[cyan]Running size='{size_name}' repeat={rep_idx}/{selected_repeats} "
                f"(seed={seed}, entries={len(ledger)}) — multi_agent...[/cyan]"
            )
            ma_res = await run_task_division_for_benchmark(
                task_description=cfg.task_description,
                ledger=ledger,
                alpha_alias=resolved_alpha,
                beta_alias=resolved_beta,
                planner_alias=resolved_planner,
                alpha_adapter_override=alpha_override,
                beta_adapter_override=beta_override,
                planner_adapter_override=planner_override,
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
            rem_anomalies: int | None = None
            ma_error = ma_res.error_reason
            if ma_res.final_report and isinstance(ma_res.final_report.get("metadata"), dict):
                meta = ma_res.final_report["metadata"]
                if "remaining_anomalies" in meta:
                    rem_anomalies = int(meta["remaining_anomalies"])
                if ma_error is None:
                    verif = ma_res.final_report.get("verification")
                    if isinstance(verif, dict) and not verif.get("passed", False):
                        ma_error = str(meta.get("error") or verif.get("details") or "")

            ma_metrics = build_run_metrics(
                size=size_name,
                repeat=rep_idx,
                seed=seed,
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
                remaining_anomalies_count=rem_anomalies,
                hops=ma_res.hops,
                subtask_count=ma_res.subtask_count,
                error_reason=ma_error or None,
                reference_pricing_per_1m_usd=cfg.reference_pricing_per_1m_usd,
                model_id_by_alias=model_id_by_alias,
            )
            all_runs.append(ma_metrics)

            if budget.limit_reached or (max_calls is not None and budget.calls_made >= max_calls):
                stopped_early = True
                c.print(
                    f"[yellow]Stopped safely at --max-calls={max_calls} "
                    f"(calls made: {budget.calls_made}).[/yellow]"
                )
                break

        if stopped_early:
            break

    bundle = BenchmarkResultsBundle(
        timestamp_utc=datetime.now(UTC).isoformat(),
        is_dry_run=dry_run,
        banner=DRY_RUN_BANNER if dry_run else "",
        sizes=selected_sizes,
        repeats=selected_repeats,
        single_alias=resolved_single,
        alpha_alias=resolved_alpha,
        beta_alias=resolved_beta,
        planner_alias=resolved_planner,
        models=models_meta,
        config=cfg.model_dump(mode="json"),
        call_estimate=estimate,
        max_calls_limit=max_calls,
        stopped_early=stopped_early,
        runs=all_runs,
    )

    save_benchmark_results(bundle, output_dir=output_dir, console=c)
    return 0, bundle
