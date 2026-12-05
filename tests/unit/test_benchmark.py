"""Unit tests for the UACP-SCL benchmark suite (zero live API calls)."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
from typing import Any

import pytest
from examples.data.make_ledger import (
    find_anomalies_baseline,
    generate_clean_ledger,
    seed_anomalies,
)
from typer.testing import CliRunner

from uacp.adapters.base import AdapterCapabilities, RateLimited
from uacp.adapters.fake_adapter import FakeAdapter
from uacp.adapters.registry import QuotaGuard
from uacp.benchmark.baseline import run_single_agent_benchmark
from uacp.benchmark.metrics import (
    BenchmarkRunMetrics,
    ModelTokenSummary,
    build_run_metrics,
    compute_active_time,
    compute_detection_metrics,
    compute_fix_rate,
    resolve_strongest_alias,
)
from uacp.benchmark.report import generate_benchmark_report, load_benchmark_results
from uacp.benchmark.runner import (
    DRY_RUN_BANNER,
    BenchmarkConfig,
    BenchmarkResultsBundle,
    SizePreset,
    estimate_max_calls,
    load_benchmark_config,
    run_benchmark,
    save_benchmark_results,
)
from uacp.cli import uacp_app
from uacp.protocol.capabilities import AgentCard, Capability, CapabilityRegistry
from uacp.runner.task_division_runner import (
    LLMCallUsage,
    default_task_division_registry,
    run_task_division_for_benchmark,
)
from uacp.scl.parser import parse_file
from uacp.scl.validate import validate, validate_strict


class _FakeClock:
    """Deterministic monotonic clock for testing active_time_s without sleeping."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _QuotaSimulatedAdapter(FakeAdapter):
    """FakeAdapter with an attached QuotaGuard using a deterministic clock."""

    def __init__(
        self,
        script: list[Any],
        *,
        clock: _FakeClock,
        quota_guard: QuotaGuard | None = None,
        work_duration_s: float = 0.25,
        **kwargs: Any,
    ) -> None:
        super().__init__(script=script, **kwargs)
        self.clock = clock
        self.quota_guard = quota_guard
        self.work_duration_s = work_duration_s

    async def invoke(self, request: Any) -> Any:
        if self.quota_guard is not None:
            await self.quota_guard.acquire()
        self.clock.advance(self.work_duration_s)
        return await super().invoke(request)


def _working_mitigate_code() -> str:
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


def test_single_agent_scl_parses_and_validates() -> None:
    doc = parse_file("examples/single_agent.scl")
    assert validate(doc) == []
    assert validate_strict(doc) is None
    assert doc.output is not None
    assert doc.output.format == "json_schema"
    assert doc.output.strict is True


def test_metric_calculations_on_handmade_inputs() -> None:
    findings = [
        {"id": "TX-1", "batch": "B1", "delta": 0.03, "type": "rounding_drift"},
        {"id": "TX-2", "batch": "B1", "delta": 0.0, "type": "duplicate_id"},
        {"id": "TX-FP", "batch": "B1", "delta": 1.0, "type": "false_positive"},
    ]
    ground_truth = [
        {"id": "TX-1", "batch": "B1", "type": "rounding_drift"},
        {"id": "TX-2", "batch": "B1", "type": "duplicate_id"},
        {"id": "TX-3", "batch": "B1", "type": "sign_flip"},
    ]

    precision, recall, f1 = compute_detection_metrics(findings, ground_truth)
    assert precision == pytest.approx(2 / 3, rel=1e-3)
    assert recall == pytest.approx(2 / 3, rel=1e-3)
    assert f1 == pytest.approx(2 / 3, rel=1e-3)

    clean = generate_clean_ledger(batches=1, entries_per_batch=12, seed=7)
    anomalous, _gt = seed_anomalies(clean, seed=7)
    assert compute_fix_rate(anomalous, clean) == 1.0
    assert compute_fix_rate(anomalous, anomalous) == 0.0
    assert compute_fix_rate(anomalous, remaining_anomalies_count=1) == pytest.approx(0.75)

    calls = [
        LLMCallUsage(
            agent_id="alpha",
            alias="alpha_default",
            provider="gemini",
            model_id="gemini-2.0-flash",
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            waited_s=1.2,
        ),
        LLMCallUsage(
            agent_id="beta",
            alias="beta_default",
            provider="groq",
            model_id="openai/gpt-oss-20b",
            input_tokens=80,
            output_tokens=40,
            total_tokens=120,
            waited_s=0.3,
        ),
    ]
    metrics = build_run_metrics(
        size="small",
        repeat=1,
        seed=42,
        system="multi_agent",
        wall_time_s=4.5,
        waited_s=1.5,
        calls=calls,
        strong_model_alias="alpha_default",
        repairs=1,
        schema_ok=True,
        findings=findings,
        ground_truth=ground_truth,
        initial_ledger=anomalous,
        corrected_ledger=clean,
        hops=6,
        subtask_count=3,
    )
    assert metrics.active_time_s == pytest.approx(3.0)
    assert metrics.input_tokens == 180
    assert metrics.output_tokens == 90
    assert metrics.total_tokens == 270
    assert metrics.llm_calls == 2
    assert metrics.strong_model_tokens == 150
    assert metrics.strong_model_calls == 1
    assert set(metrics.per_model_tokens.keys()) == {"alpha_default", "beta_default"}
    assert metrics.hops == 6
    assert metrics.subtask_count == 3


def test_resolve_strongest_alias_from_registry() -> None:
    reg, aliases = default_task_division_registry(
        alpha_alias="alpha_default",
        beta_alias="beta_default",
    )
    assert resolve_strongest_alias(reg, aliases) == "alpha_default"

    custom_reg = CapabilityRegistry()
    custom_reg.register(
        AgentCard(
            agent_id="worker_a",
            engine="groq",
            capabilities=[Capability(name="c1", complexity_level=2)],
        )
    )
    custom_reg.register(
        AgentCard(
            agent_id="worker_b",
            engine="gemini",
            capabilities=[Capability(name="c2", complexity_level=5)],
        )
    )
    assert resolve_strongest_alias(
        custom_reg, {"worker_a": "alias_low", "worker_b": "alias_high"}
    ) == "alias_high"


def test_active_time_calculation_with_quota_guard_and_backoff() -> None:
    assert compute_active_time(10.0, 7.25) == pytest.approx(2.75)
    assert compute_active_time(1.0, 2.0) == 0.0

    clock = _FakeClock(start=0.0)

    async def fake_sleep(delay: float) -> None:
        clock.advance(delay)

    clean = generate_clean_ledger(batches=1, entries_per_batch=12, seed=42)
    ledger, gt = seed_anomalies(clean, seed=42)
    anomalies = find_anomalies_baseline(ledger)
    reply = {
        "anomalies": [
            {
                "id": a["id"],
                "batch": a["batch"],
                "delta": float(a.get("delta", 0.0)),
                "type": a["type"],
                "evidence": "detected",
            }
            for a in anomalies
        ],
        "python_code": _working_mitigate_code(),
        "rationale": "ok",
        "risks": [],
    }

    # QuotaGuard: 1 req/min triggers a ~60s sleep on the 2nd request (e.g. after 1st failed code)
    qg = QuotaGuard(requests_per_minute=1, clock=clock, sleep=fake_sleep)
    bad_reply = {**reply, "python_code": "import os\ndef mitigate(ledger): return ledger, []"}
    adapter = _QuotaSimulatedAdapter(
        script=[bad_reply, reply],
        clock=clock,
        quota_guard=qg,
        work_duration_s=0.5,
        capabilities=AdapterCapabilities(
            supports_native_schema=True, supports_system_role=True, max_context=131072
        ),
    )

    res = asyncio.run(
        run_single_agent_benchmark(
            task_description="Audit and mitigate",
            ledger=ledger,
            ground_truth=gt,
            adapter_override=adapter,
            clock=clock,
        )
    )

    # First call: 0.5s work; second call (repair): ~59.5s quota sleep + 0.5s work
    assert res.repairs == 1
    assert res.llm_calls == 2
    assert res.waited_s == pytest.approx(59.5, abs=0.01)
    assert res.wall_time_s >= 60.0
    assert res.active_time_s == pytest.approx(res.wall_time_s - res.waited_s, abs=1e-4)
    assert res.active_time_s < 5.0
    assert res.fix_rate == 1.0


def test_active_time_tracks_alpha_backoff_sleep() -> None:
    clock = _FakeClock(start=0.0)
    orig_sleep = asyncio.sleep

    # Intercept sleep indirectly by triggering RateLimited with short retry_after
    clean = generate_clean_ledger(batches=1, entries_per_batch=12, seed=11)
    ledger, gt = seed_anomalies(clean, seed=11)
    anomalies = find_anomalies_baseline(ledger)

    alpha_adapter = _QuotaSimulatedAdapter(
        script=[
            RateLimited("429", retry_after=0.05),
            {
                "audit_complete": True,
                "anomalies": [
                    {
                        "id": a["id"],
                        "batch": a["batch"],
                        "delta": float(a.get("delta", 0.0)),
                        "type": a["type"],
                        "evidence": "found",
                    }
                    for a in anomalies
                ],
            },
        ],
        clock=clock,
        work_duration_s=0.1,
        capabilities=AdapterCapabilities(
            supports_native_schema=True, supports_system_role=True, max_context=131072
        ),
    )
    beta_adapter = _QuotaSimulatedAdapter(
        script=[
            {
                "task_summary": "Audit & remediate",
                "subtasks": [
                    {
                        "id": "subtask-1",
                        "title": "Audit",
                        "description": "Audit ledger",
                        "complexity_score": 8,
                        "complexity_tier": "high",
                        "required_capability": "financial_audit",
                        "estimated_tokens": 500,
                        "depends_on": [],
                        "proposed_assignee": "alpha",
                    },
                    {
                        "id": "subtask-2",
                        "title": "Mitigate",
                        "description": "Fix ledger",
                        "complexity_score": 4,
                        "complexity_tier": "low",
                        "required_capability": "remediation_execution",
                        "estimated_tokens": 500,
                        "depends_on": ["subtask-1"],
                        "proposed_assignee": "beta",
                    },
                ],
            },
            {
                "python_code": _working_mitigate_code(),
                "rationale": "fixed",
                "risks": [],
            },
        ],
        clock=clock,
        work_duration_s=0.1,
        capabilities=AdapterCapabilities(
            supports_native_schema=True, supports_system_role=True, max_context=131072
        ),
    )
    assert orig_sleep is asyncio.sleep

    res = asyncio.run(
        run_task_division_for_benchmark(
            task_description="Audit and mitigate",
            ledger=ledger,
            alpha_adapter_override=alpha_adapter,
            beta_adapter_override=beta_adapter,
            clock=clock,
        )
    )
    assert res.exit_code == 0
    assert res.waited_s >= 0.0
    assert res.wall_time_s >= res.waited_s
    assert len(res.calls) == 4  # 1 planner (beta) + 1 failed alpha + 1 retried alpha + 1 beta
    assert res.calls[0].alias == "beta_default"
    assert res.calls[0].intent == "task_planning"
    assert res.findings
    assert res.final_report is not None
    assert len(gt) == 4


def test_single_agent_context_limit_fails_without_truncating() -> None:
    clean = generate_clean_ledger(batches=1, entries_per_batch=12, seed=42)
    ledger, gt = seed_anomalies(clean, seed=42)

    tiny_adapter = FakeAdapter(
        script=[{"should_never_be_called": True}],
        capabilities=AdapterCapabilities(
            supports_native_schema=True,
            supports_system_role=True,
            max_context=50,
        ),
    )

    metrics = asyncio.run(
        run_single_agent_benchmark(
            task_description="Audit whole ledger",
            ledger=ledger,
            ground_truth=gt,
            adapter_override=tiny_adapter,
        )
    )

    assert metrics.error_reason == "context_limit"
    assert metrics.schema_ok is False
    assert metrics.llm_calls == 0
    assert metrics.total_tokens == 0
    assert metrics.f1 == 0.0
    assert metrics.fix_rate == 0.0
    assert len(tiny_adapter.recorded_requests) == 0


def test_call_estimator_and_max_calls_stop(tmp_path: Path) -> None:
    cfg = load_benchmark_config("config/benchmark.yaml")
    est = estimate_max_calls(cfg, ["small", "medium"], repeats=2)

    assert est.sizes == ["small", "medium"]
    assert est.repeats == 2
    assert len(est.per_size) == 2
    # small: 1 batch, 12 entries -> 1 alpha chunk -> expected/rep = 1 + 4 = 5 -> x2 = 10
    # medium: 2 batches, 16 entries -> 2 alpha chunks -> expected/rep = 1 + 5 = 6 -> x2 = 12
    assert est.expected_total_calls == 22
    assert est.max_total_calls > est.expected_total_calls

    # Test --max-calls stops safely and still writes results without exceeding cap
    exit_code, bundle = asyncio.run(
        run_benchmark(
            sizes=["small", "medium"],
            repeats=2,
            max_calls=2,
            dry_run=True,
            output_dir=tmp_path,
        )
    )
    assert exit_code == 0
    assert bundle is not None
    assert bundle.stopped_early is True
    total_actual_calls = sum(r.llm_calls for r in bundle.runs)
    assert total_actual_calls <= 2
    assert any(r.error_reason == "max_calls_exceeded" for r in bundle.runs) or len(bundle.runs) < 4


def test_save_benchmark_results_never_overwrites_silently(tmp_path: Path) -> None:
    cfg = BenchmarkConfig(
        task_description="Test",
        sizes={"small": SizePreset(batches=1, entries_per_batch=12)},
    )
    bundle1 = BenchmarkResultsBundle(
        timestamp_utc="2026-12-05T10:00:00+00:00",
        is_dry_run=False,
        sizes=["small"],
        repeats=1,
        single_alias="alpha_default",
        alpha_alias="alpha_default",
        beta_alias="beta_default",
        config=cfg.model_dump(),
        runs=[],
    )
    bundle2 = bundle1.model_copy(update={"timestamp_utc": "2026-12-05T10:01:00+00:00"})

    ts1, canon1, _ptr1 = save_benchmark_results(bundle1, output_dir=tmp_path)
    ts2, canon2, ptr2 = save_benchmark_results(bundle2, output_dir=tmp_path)

    assert ts1 != ts2
    assert ts1.is_file()
    assert ts2.is_file()
    assert canon1 == canon2 == tmp_path / "benchmark_results.json"
    ptr_data = json.loads(ptr2.read_text(encoding="utf-8"))
    assert ptr_data["latest_filename"] == ts2.name


def test_report_generation_and_computed_verdict_when_multi_agent_is_worse(
    tmp_path: Path,
) -> None:
    sample_runs = [
        # Single agent performs BETTER on tokens, time, F1, and fix_rate
        BenchmarkRunMetrics(
            size="small",
            repeat=1,
            seed=42,
            system="single_agent",
            wall_time_s=1.2,
            waited_s=0.2,
            active_time_s=1.0,
            input_tokens=400,
            output_tokens=100,
            total_tokens=500,
            llm_calls=1,
            repairs=0,
            strong_model_alias="alpha_default",
            strong_model_tokens=500,
            strong_model_calls=1,
            schema_ok=True,
            precision=1.0,
            recall=1.0,
            f1=1.0,
            fix_rate=1.0,
        ),
        BenchmarkRunMetrics(
            size="small",
            repeat=2,
            seed=43,
            system="single_agent",
            wall_time_s=1.4,
            waited_s=0.2,
            active_time_s=1.2,
            input_tokens=420,
            output_tokens=120,
            total_tokens=540,
            llm_calls=1,
            repairs=0,
            strong_model_alias="alpha_default",
            strong_model_tokens=540,
            strong_model_calls=1,
            schema_ok=True,
            precision=1.0,
            recall=1.0,
            f1=1.0,
            fix_rate=1.0,
        ),
        # Multi-agent performs WORSE on total tokens, active time, F1, and fix_rate
        # (while using fewer strong-model tokens)
        BenchmarkRunMetrics(
            size="small",
            repeat=1,
            seed=42,
            system="multi_agent",
            wall_time_s=3.5,
            waited_s=1.0,
            active_time_s=2.5,
            input_tokens=700,
            output_tokens=200,
            total_tokens=900,
            llm_calls=4,
            repairs=1,
            strong_model_alias="alpha_default",
            strong_model_tokens=300,
            strong_model_calls=2,
            schema_ok=True,
            precision=0.8,
            recall=0.7,
            f1=0.7467,
            fix_rate=0.75,
            hops=6,
            subtask_count=3,
        ),
        BenchmarkRunMetrics(
            size="small",
            repeat=2,
            seed=43,
            system="multi_agent",
            wall_time_s=4.0,
            waited_s=1.0,
            active_time_s=3.0,
            input_tokens=750,
            output_tokens=250,
            total_tokens=1000,
            llm_calls=4,
            repairs=1,
            strong_model_alias="alpha_default",
            strong_model_tokens=350,
            strong_model_calls=2,
            schema_ok=True,
            precision=0.85,
            recall=0.75,
            f1=0.7969,
            fix_rate=0.75,
            hops=6,
            subtask_count=3,
        ),
    ]

    bundle = BenchmarkResultsBundle(
        timestamp_utc="2026-12-05T11:00:00+00:00",
        is_dry_run=False,
        sizes=["small"],
        repeats=2,
        single_alias="alpha_default",
        alpha_alias="alpha_default",
        beta_alias="beta_default",
        runs=sample_runs,
    )
    sample_json = tmp_path / "sample_results.json"
    sample_json.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")

    loaded = load_benchmark_results(sample_json)
    artifacts = generate_benchmark_report(loaded, output_dir=tmp_path)

    md_text = artifacts.markdown_path.read_text(encoding="utf-8")
    assert "## Verdict" in md_text
    # Expect higher total tokens, lower strong-model tokens, lower F1/fix_rate, and slower time
    assert "+82.7% total tokens" in md_text
    assert "-37.5% strong-model tokens" in md_text
    assert "slower" in md_text
    assert "-22.8 points F1" in md_text
    assert "-25.0 points fix_rate" in md_text
    assert "Worse on:" in md_text
    assert "min to max" in md_text

    # Check CSV output
    with open(artifacts.csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert any(r["metric"] == "active_time_s" and r["system"] == "multi_agent" for r in rows)

    # If matplotlib is installed, all 6 PNG charts (including estimated_cost_usd.png) are created
    try:
        import matplotlib  # noqa: F401

        assert len(artifacts.chart_paths) == 6
        for p in artifacts.chart_paths:
            assert p.is_file()
        assert any(p.name == "estimated_cost_usd.png" for p in artifacts.chart_paths)
    except ImportError:
        assert artifacts.chart_paths == []


def test_dry_run_labelling_and_cli_integration(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        uacp_app,
        [
            "benchmark",
            "run",
            "--dry-run",
            "--sizes",
            "small",
            "--repeats",
            "1",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert DRY_RUN_BANNER in result.output

    json_files = list(tmp_path.glob("*.json"))
    assert json_files
    assert all(p.name.startswith("DRYRUN_") for p in json_files)
    assert not (tmp_path / "benchmark_results.json").exists()
    assert not (tmp_path / "benchmark_summary.md").exists()
    assert not (tmp_path / "benchmark_summary.csv").exists()

    summary_md = tmp_path / "DRYRUN_benchmark_summary.md"
    summary_csv = tmp_path / "DRYRUN_benchmark_summary.csv"
    assert summary_md.is_file()
    assert summary_csv.is_file()
    assert DRY_RUN_BANNER in summary_md.read_text(encoding="utf-8")
    assert DRY_RUN_BANNER in summary_csv.read_text(encoding="utf-8")

    # Verify offline `uacp benchmark report --input ...` preserves DRYRUN labelling
    rep_res = runner.invoke(
        uacp_app,
        [
            "benchmark",
            "report",
            "--input",
            str(tmp_path / "DRYRUN_benchmark_results.json"),
        ],
    )
    assert rep_res.exit_code == 0, rep_res.output
    assert DRY_RUN_BANNER in rep_res.output

    charts_dir = tmp_path / "charts"
    if charts_dir.exists():
        for chart_file in charts_dir.glob("*.png"):
            assert chart_file.name.startswith("DRYRUN_")


def test_cli_space_separated_sizes_and_wrapper_script(tmp_path: Path) -> None:
    from scripts.run_benchmark import main as wrapper_main

    runner = CliRunner()
    res = runner.invoke(
        uacp_app,
        [
            "benchmark",
            "run",
            "--dry-run",
            "--sizes",
            "small",
            "medium",
            "--repeats",
            "1",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert res.exit_code == 0, res.output
    bundle = load_benchmark_results(tmp_path / "DRYRUN_benchmark_results.json")
    assert bundle.sizes == ["small", "medium"]
    assert len(bundle.runs) == 4  # 2 sizes * 1 repeat * 2 systems

    # Test thin wrapper script directly
    wrapper_dir = tmp_path / "wrapper"
    rc = wrapper_main(
        [
            "run",
            "--dry-run",
            "--sizes",
            "small",
            "--repeats",
            "1",
            "--output-dir",
            str(wrapper_dir),
        ]
    )
    assert rc == 0
    assert (wrapper_dir / "DRYRUN_benchmark_results.json").is_file()
    rc_rep = wrapper_main(
        ["report", "--input", str(wrapper_dir / "DRYRUN_benchmark_results.json")]
    )
    assert rc_rep == 0


def test_single_agent_sandbox_repair_limit_and_honest_failure() -> None:
    clean = generate_clean_ledger(batches=1, entries_per_batch=12, seed=42)
    ledger, gt = seed_anomalies(clean, seed=42)
    anomalies = find_anomalies_baseline(ledger)
    bad_reply = {
        "anomalies": [
            {
                "id": a["id"],
                "batch": a["batch"],
                "delta": float(a.get("delta", 0.0)),
                "type": a["type"],
                "evidence": "found",
            }
            for a in anomalies
        ],
        "python_code": "import os\ndef mitigate(ledger): return ledger, []",
        "rationale": "unsafe",
        "risks": [],
    }
    adapter = FakeAdapter(
        script=[bad_reply, bad_reply],
        capabilities=AdapterCapabilities(
            supports_native_schema=True, supports_system_role=True, max_context=131072
        ),
    )

    metrics = asyncio.run(
        run_single_agent_benchmark(
            task_description="Audit and fix",
            ledger=ledger,
            ground_truth=gt,
            adapter_override=adapter,
        )
    )
    assert metrics.llm_calls == 2  # initial + 1 code repair (same limit as Beta)
    assert metrics.repairs == 1
    assert metrics.schema_ok is True
    assert metrics.fix_rate == 0.0
    assert metrics.error_reason is not None
    assert metrics.error_reason.startswith("sandbox_failed:")


def test_live_confirmation_aborts_without_yes_in_non_tty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    exit_code, bundle = asyncio.run(
        run_benchmark(
            sizes=["small"],
            repeats=1,
            yes=False,
            dry_run=False,
            output_dir=tmp_path,
        )
    )
    assert exit_code == 1
    assert bundle is None


def test_secret_scrubbing_in_saved_results(tmp_path: Path) -> None:
    cfg = BenchmarkConfig(
        task_description="Test",
        sizes={"small": SizePreset(batches=1, entries_per_batch=12)},
    )
    leaky_run = build_run_metrics(
        size="small",
        repeat=1,
        seed=42,
        system="single_agent",
        wall_time_s=1.0,
        waited_s=0.0,
        calls=[],
        strong_model_alias="alpha_default",
        repairs=0,
        schema_ok=False,
        findings=[],
        ground_truth=[],
        initial_ledger=[],
        error_reason=(
            "ProviderError: leaked AIzaSyDummySecretKey1234567890 and "
            "gsk_AbCdEfGhIjKlMnOpQrStUv"
        ),
    )
    bundle = BenchmarkResultsBundle(
        timestamp_utc="2026-12-05T11:30:00+00:00",
        is_dry_run=False,
        sizes=["small"],
        repeats=1,
        single_alias="alpha_default",
        alpha_alias="alpha_default",
        beta_alias="beta_default",
        config=cfg.model_dump(),
        runs=[leaky_run],
    )
    _ts, canon, _ptr = save_benchmark_results(bundle, output_dir=tmp_path)
    raw_text = canon.read_text(encoding="utf-8")
    assert "AIzaSyDummySecretKey" not in raw_text
    assert "gsk_AbCdEfGhIjKlMnOpQrStUv" not in raw_text
    assert "***REDACTED***" in raw_text


def test_failed_zero_token_runs_excluded_from_averages_and_counted_in_failures(
    tmp_path: Path,
) -> None:
    cfg = load_benchmark_config("config/benchmark.yaml")
    pricing_keys = [k for k in cfg.reference_pricing_per_1m_usd if k != "default"]
    strong_id, fast_id = pricing_keys[0], pricing_keys[-1]

    runs = [
        # small single_agent: 1 completed + 2 rate-limited 0-token failures
        BenchmarkRunMetrics(
            size="small",
            repeat=1,
            seed=42,
            system="single_agent",
            wall_time_s=42.0,
            waited_s=2.0,
            active_time_s=40.0,
            input_tokens=2000,
            output_tokens=2000,
            total_tokens=4000,
            llm_calls=1,
            strong_model_alias="alpha_default",
            strong_model_tokens=4000,
            strong_model_calls=1,
            per_model_tokens={
                "alpha_default": ModelTokenSummary(
                    alias="alpha_default",
                    provider="gemini",
                    model_id=strong_id,
                    input_tokens=2000,
                    output_tokens=2000,
                    total_tokens=4000,
                    llm_calls=1,
                )
            },
            schema_ok=True,
            precision=0.5,
            recall=0.5,
            f1=0.5,
            fix_rate=0.75,
        ),
        BenchmarkRunMetrics(
            size="small",
            repeat=2,
            seed=43,
            system="single_agent",
            wall_time_s=150.0,
            active_time_s=150.0,
            total_tokens=0,
            llm_calls=1,
            strong_model_alias="alpha_default",
            strong_model_tokens=0,
            strong_model_calls=1,
            schema_ok=False,
            f1=0.0,
            fix_rate=0.0,
            error_reason="rate_limited",
        ),
        BenchmarkRunMetrics(
            size="small",
            repeat=3,
            seed=44,
            system="single_agent",
            wall_time_s=150.0,
            active_time_s=150.0,
            total_tokens=0,
            llm_calls=1,
            strong_model_alias="alpha_default",
            strong_model_tokens=0,
            strong_model_calls=1,
            schema_ok=False,
            f1=0.0,
            fix_rate=0.0,
            error_reason="rate_limited",
        ),
        # small multi_agent: 2 completed + 1 rate-limited 0-token failure
        BenchmarkRunMetrics(
            size="small",
            repeat=1,
            seed=42,
            system="multi_agent",
            wall_time_s=125.0,
            waited_s=5.0,
            active_time_s=120.0,
            input_tokens=3600,
            output_tokens=2400,
            total_tokens=6000,
            llm_calls=3,
            strong_model_alias="alpha_default",
            strong_model_tokens=2600,
            strong_model_calls=1,
            per_model_tokens={
                "alpha_default": ModelTokenSummary(
                    alias="alpha_default",
                    provider="gemini",
                    model_id=strong_id,
                    input_tokens=1800,
                    output_tokens=800,
                    total_tokens=2600,
                    llm_calls=1,
                ),
                "beta_default": ModelTokenSummary(
                    alias="beta_default",
                    provider="groq",
                    model_id=fast_id,
                    input_tokens=1800,
                    output_tokens=1600,
                    total_tokens=3400,
                    llm_calls=2,
                ),
            },
            schema_ok=True,
            precision=0.75,
            recall=0.75,
            f1=0.75,
            fix_rate=1.0,
            hops=5,
            subtask_count=2,
        ),
        BenchmarkRunMetrics(
            size="small",
            repeat=2,
            seed=43,
            system="multi_agent",
            wall_time_s=125.0,
            waited_s=5.0,
            active_time_s=120.0,
            input_tokens=3600,
            output_tokens=2400,
            total_tokens=6000,
            llm_calls=3,
            strong_model_alias="alpha_default",
            strong_model_tokens=2600,
            strong_model_calls=1,
            per_model_tokens={
                "alpha_default": ModelTokenSummary(
                    alias="alpha_default",
                    provider="gemini",
                    model_id=strong_id,
                    input_tokens=1800,
                    output_tokens=800,
                    total_tokens=2600,
                    llm_calls=1,
                ),
                "beta_default": ModelTokenSummary(
                    alias="beta_default",
                    provider="groq",
                    model_id=fast_id,
                    input_tokens=1800,
                    output_tokens=1600,
                    total_tokens=3400,
                    llm_calls=2,
                ),
            },
            schema_ok=True,
            precision=0.75,
            recall=0.75,
            f1=0.75,
            fix_rate=1.0,
            hops=5,
            subtask_count=2,
        ),
        BenchmarkRunMetrics(
            size="small",
            repeat=3,
            seed=44,
            system="multi_agent",
            wall_time_s=15.0,
            active_time_s=15.0,
            total_tokens=0,
            llm_calls=1,
            strong_model_alias="alpha_default",
            strong_model_tokens=0,
            strong_model_calls=0,
            schema_ok=False,
            f1=0.0,
            fix_rate=0.0,
            error_reason="rate_limited",
        ),
        # medium: 0/1 completed for both systems
        BenchmarkRunMetrics(
            size="medium",
            repeat=1,
            seed=42,
            system="single_agent",
            wall_time_s=12.0,
            active_time_s=12.0,
            total_tokens=0,
            llm_calls=1,
            strong_model_alias="alpha_default",
            schema_ok=False,
            error_reason="rate_limited",
        ),
        BenchmarkRunMetrics(
            size="medium",
            repeat=1,
            seed=42,
            system="multi_agent",
            wall_time_s=12.0,
            active_time_s=12.0,
            total_tokens=0,
            llm_calls=1,
            strong_model_alias="alpha_default",
            schema_ok=False,
            error_reason="rate_limited",
        ),
    ]

    bundle = BenchmarkResultsBundle(
        timestamp_utc="2026-12-05T14:00:00+00:00",
        is_dry_run=False,
        sizes=["small", "medium"],
        repeats=3,
        single_alias="alpha_default",
        alpha_alias="alpha_default",
        beta_alias="beta_default",
        planner_alias="beta_default",
        runs=runs,
    )
    artifacts = generate_benchmark_report(bundle, output_dir=tmp_path)
    md_text = artifacts.markdown_path.read_text(encoding="utf-8")

    # small completed-only averages: SA 4000 vs MA 6000 (+50.0%), NOT distorted by 0-token fails
    assert "| Total Tokens | 4,000.0 (4,000 to 4,000) | 6,000.0 (6,000 to 6,000) |" in md_text
    assert (
        "| Active Time (s) | 40.000s (40.000 to 40.000) | 120.000s (120.000 to 120.000) |"
        in md_text
    )
    assert "| Schema Valid Rate | 33.3% (1/3) | 66.7% (2/3) |" in md_text
    assert "| Failures / Errors | 2 (rate_limited; rate_limited) |" in md_text
    assert "(completed: 0.500)" in md_text
    assert "(completed: 0.750)" in md_text
    assert "N/A (0/1 completed)" in md_text
    assert "+50.0% total tokens" in md_text
    assert "-35.0% strong-model tokens" in md_text
    assert "provider rate limits" in md_text


def test_estimated_cost_and_fast_model_offload_from_config() -> None:
    cfg = load_benchmark_config("config/benchmark.yaml")
    assert cfg.planner_alias == "beta_default"
    assert "default" in cfg.reference_pricing_per_1m_usd
    assert cfg.reference_pricing_per_1m_usd["default"].input == 0.0
    assert cfg.reference_pricing_per_1m_usd["default"].output == 0.0

    # Derive expected prices directly from YAML config
    model_ids = [k for k in cfg.reference_pricing_per_1m_usd if k != "default"]
    assert len(model_ids) >= 2
    strong_model_id = model_ids[0]
    fast_model_id = model_ids[-1]
    strong_price = cfg.reference_pricing_per_1m_usd[strong_model_id]
    fast_price = cfg.reference_pricing_per_1m_usd[fast_model_id]

    sa_calls = [
        LLMCallUsage(
            agent_id="single_agent",
            alias="alpha_default",
            provider="gemini",
            model_id=strong_model_id,
            input_tokens=2000,
            output_tokens=1000,
            total_tokens=3000,
        )
    ]
    sa_metrics = build_run_metrics(
        size="small",
        repeat=1,
        seed=42,
        system="single_agent",
        wall_time_s=2.0,
        waited_s=0.0,
        calls=sa_calls,
        strong_model_alias="alpha_default",
        repairs=0,
        schema_ok=True,
        findings=[],
        ground_truth=[],
        initial_ledger=[],
    )
    expected_sa_cost = (2000 * strong_price.input + 1000 * strong_price.output) / 1_000_000.0
    assert sa_metrics.estimated_cost_usd == pytest.approx(expected_sa_cost)
    assert sa_metrics.fast_model_offload_pct == pytest.approx(0.0)

    ma_calls = [
        LLMCallUsage(
            agent_id="planner",
            alias="beta_default",
            provider="groq",
            model_id=fast_model_id,
            input_tokens=1000,
            output_tokens=500,
            total_tokens=1500,
        ),
        LLMCallUsage(
            agent_id="alpha",
            alias="alpha_default",
            provider="gemini",
            model_id=strong_model_id,
            input_tokens=1000,
            output_tokens=500,
            total_tokens=1500,
        ),
        LLMCallUsage(
            agent_id="beta",
            alias="beta_default",
            provider="groq",
            model_id=fast_model_id,
            input_tokens=1000,
            output_tokens=1000,
            total_tokens=2000,
        ),
    ]
    ma_metrics = build_run_metrics(
        size="small",
        repeat=1,
        seed=42,
        system="multi_agent",
        wall_time_s=3.0,
        waited_s=0.0,
        calls=ma_calls,
        strong_model_alias="alpha_default",
        repairs=0,
        schema_ok=True,
        findings=[],
        ground_truth=[],
        initial_ledger=[],
    )
    expected_ma_cost = (
        (1000 * strong_price.input + 500 * strong_price.output)
        + (2000 * fast_price.input + 1500 * fast_price.output)
    ) / 1_000_000.0
    assert ma_metrics.estimated_cost_usd == pytest.approx(expected_ma_cost)
    assert ma_metrics.fast_model_offload_pct == pytest.approx(70.0)

    # Unlisted model ID reports None (rendered as N/A in reports)
    unknown_calls = [
        LLMCallUsage(
            agent_id="single_agent",
            alias="custom_alias",
            provider="fake",
            model_id="unlisted-model-id",
            input_tokens=500,
            output_tokens=500,
            total_tokens=1000,
        )
    ]
    unknown_metrics = build_run_metrics(
        size="small",
        repeat=1,
        seed=42,
        system="single_agent",
        wall_time_s=1.0,
        waited_s=0.0,
        calls=unknown_calls,
        strong_model_alias="custom_alias",
        repairs=0,
        schema_ok=True,
        findings=[],
        ground_truth=[],
        initial_ledger=[],
    )
    assert unknown_metrics.estimated_cost_usd is None


def test_planner_alias_routes_task_planning_to_beta_default() -> None:
    clean = generate_clean_ledger(batches=1, entries_per_batch=12, seed=42)
    ledger, gt = seed_anomalies(clean, seed=42)
    anomalies = find_anomalies_baseline(ledger)

    alpha_adapter = FakeAdapter(
        script=[
            {
                "audit_complete": True,
                "anomalies": [
                    {
                        "id": a["id"],
                        "batch": a["batch"],
                        "delta": float(a.get("delta", 0.0)),
                        "type": a["type"],
                        "evidence": "found",
                    }
                    for a in anomalies
                ],
            }
        ],
        capabilities=AdapterCapabilities(
            supports_native_schema=True, supports_system_role=True, max_context=131072
        ),
    )
    beta_adapter = FakeAdapter(
        script=[
            {
                "task_summary": "Audit & remediate",
                "subtasks": [
                    {
                        "id": "subtask-1",
                        "title": "Audit",
                        "description": "Audit ledger",
                        "complexity_score": 8,
                        "complexity_tier": "high",
                        "required_capability": "financial_audit",
                        "estimated_tokens": 500,
                        "depends_on": [],
                        "proposed_assignee": "alpha",
                    },
                    {
                        "id": "subtask-2",
                        "title": "Mitigate",
                        "description": "Fix ledger",
                        "complexity_score": 4,
                        "complexity_tier": "low",
                        "required_capability": "remediation_execution",
                        "estimated_tokens": 500,
                        "depends_on": ["subtask-1"],
                        "proposed_assignee": "beta",
                    },
                ],
            },
            {
                "python_code": _working_mitigate_code(),
                "rationale": "fixed",
                "risks": [],
            },
        ],
        capabilities=AdapterCapabilities(
            supports_native_schema=True, supports_system_role=True, max_context=131072
        ),
    )

    res = asyncio.run(
        run_task_division_for_benchmark(
            task_description="Audit and mitigate",
            ledger=ledger,
            alpha_alias="alpha_default",
            beta_alias="beta_default",
            planner_alias="beta_default",
            alpha_adapter_override=alpha_adapter,
            beta_adapter_override=beta_adapter,
        )
    )
    assert res.exit_code == 0
    assert len(res.calls) == 3
    planner_calls = [c for c in res.calls if c.intent == "task_planning"]
    assert len(planner_calls) == 1
    assert planner_calls[0].alias == "beta_default"

    metrics = build_run_metrics(
        size="small",
        repeat=1,
        seed=42,
        system="multi_agent",
        wall_time_s=res.wall_time_s,
        waited_s=res.waited_s,
        calls=res.calls,
        strong_model_alias="alpha_default",
        repairs=res.repairs,
        schema_ok=True,
        findings=res.findings,
        ground_truth=gt,
        initial_ledger=ledger,
        hops=res.hops,
        subtask_count=res.subtask_count,
    )
    assert metrics.strong_model_calls == 1
    assert metrics.per_model_tokens["beta_default"].llm_calls == 2
    assert metrics.per_model_tokens["alpha_default"].llm_calls == 1
    assert metrics.fast_model_offload_pct is not None and metrics.fast_model_offload_pct > 0.0

    cfg = load_benchmark_config("config/benchmark.yaml")
    est_beta_plan = estimate_max_calls(cfg, ["small"], repeats=1)
    est_alpha_plan = estimate_max_calls(
        cfg.model_copy(update={"planner_alias": "alpha_default"}), ["small"], repeats=1
    )
    assert (
        est_beta_plan.expected_strong_total_calls
        == est_alpha_plan.expected_strong_total_calls - 1
    )


def test_regenerate_report_from_mixed_completed_and_rate_limited_fixture(
    tmp_path: Path,
) -> None:
    cfg = load_benchmark_config("config/benchmark.yaml")
    pricing_keys = [k for k in cfg.reference_pricing_per_1m_usd if k != "default"]
    strong_model_id = pricing_keys[0]
    fast_model_id = pricing_keys[-1]

    # Pre-upgrade JSON bundle without precomputed estimated_cost_usd / fast_model_offload_pct
    raw_bundle = {
        "timestamp_utc": "2026-12-05T13:55:54+00:00",
        "is_dry_run": False,
        "sizes": ["small", "medium"],
        "repeats": 2,
        "single_alias": "alpha_default",
        "alpha_alias": "alpha_default",
        "beta_alias": "beta_default",
        "models": {
            "alpha_default": {
                "alias": "alpha_default",
                "provider": "gemini",
                "model_id": strong_model_id,
            },
            "beta_default": {
                "alias": "beta_default",
                "provider": "groq",
                "model_id": fast_model_id,
            },
        },
        "runs": [
            {
                "size": "small",
                "repeat": 1,
                "seed": 42,
                "system": "single_agent",
                "wall_time_s": 140.0,
                "waited_s": 0.0,
                "active_time_s": 140.0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "llm_calls": 1,
                "strong_model_alias": "alpha_default",
                "strong_model_tokens": 0,
                "strong_model_calls": 1,
                "schema_ok": False,
                "f1": 0.0,
                "fix_rate": 0.0,
                "error_reason": "rate_limited",
            },
            {
                "size": "small",
                "repeat": 2,
                "seed": 43,
                "system": "single_agent",
                "wall_time_s": 40.0,
                "waited_s": 0.0,
                "active_time_s": 40.0,
                "input_tokens": 2000,
                "output_tokens": 1800,
                "total_tokens": 3800,
                "llm_calls": 1,
                "strong_model_alias": "alpha_default",
                "strong_model_tokens": 3800,
                "strong_model_calls": 1,
                "per_model_tokens": {
                    "alpha_default": {
                        "alias": "alpha_default",
                        "provider": "gemini",
                        "model_id": strong_model_id,
                        "input_tokens": 2000,
                        "output_tokens": 1800,
                        "total_tokens": 3800,
                        "llm_calls": 1,
                    }
                },
                "schema_ok": True,
                "precision": 0.5,
                "recall": 0.5,
                "f1": 0.5,
                "fix_rate": 0.75,
            },
            {
                "size": "small",
                "repeat": 1,
                "seed": 42,
                "system": "multi_agent",
                "wall_time_s": 100.0,
                "waited_s": 0.0,
                "active_time_s": 100.0,
                "input_tokens": 3800,
                "output_tokens": 2200,
                "total_tokens": 6000,
                "llm_calls": 3,
                "strong_model_alias": "alpha_default",
                "strong_model_tokens": 2600,
                "strong_model_calls": 2,
                "per_model_tokens": {
                    "alpha_default": {
                        "alias": "alpha_default",
                        "provider": "gemini",
                        "model_id": strong_model_id,
                        "input_tokens": 2000,
                        "output_tokens": 600,
                        "total_tokens": 2600,
                        "llm_calls": 2,
                    },
                    "beta_default": {
                        "alias": "beta_default",
                        "provider": "groq",
                        "model_id": fast_model_id,
                        "input_tokens": 1800,
                        "output_tokens": 1600,
                        "total_tokens": 3400,
                        "llm_calls": 1,
                    },
                },
                "schema_ok": True,
                "precision": 0.75,
                "recall": 0.75,
                "f1": 0.75,
                "fix_rate": 1.0,
                "hops": 5,
                "subtask_count": 2,
            },
            {
                "size": "small",
                "repeat": 2,
                "seed": 43,
                "system": "multi_agent",
                "wall_time_s": 16.0,
                "waited_s": 0.0,
                "active_time_s": 16.0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "llm_calls": 1,
                "strong_model_alias": "alpha_default",
                "strong_model_tokens": 0,
                "strong_model_calls": 1,
                "schema_ok": False,
                "f1": 0.0,
                "fix_rate": 0.0,
                "error_reason": "rate_limited",
            },
            {
                "size": "medium",
                "repeat": 1,
                "seed": 42,
                "system": "single_agent",
                "wall_time_s": 12.0,
                "active_time_s": 12.0,
                "total_tokens": 0,
                "llm_calls": 1,
                "strong_model_alias": "alpha_default",
                "schema_ok": False,
                "error_reason": "rate_limited",
            },
            {
                "size": "medium",
                "repeat": 1,
                "seed": 42,
                "system": "multi_agent",
                "wall_time_s": 12.0,
                "active_time_s": 12.0,
                "total_tokens": 0,
                "llm_calls": 1,
                "strong_model_alias": "alpha_default",
                "schema_ok": False,
                "error_reason": "rate_limited",
            },
        ],
    }

    fixture_path = tmp_path / "fixture_results.json"
    fixture_path.write_text(json.dumps(raw_bundle), encoding="utf-8")

    artifacts = generate_benchmark_report(fixture_path, output_dir=tmp_path)
    md_text = artifacts.markdown_path.read_text(encoding="utf-8")
    assert "Estimated Cost (USD / 1k runs)" in md_text
    assert "Fast-Model Offload (%)" in md_text
    assert "estimated cost" in md_text
    assert "fast-model offload" in md_text
    # Ensure completed-run token delta is +57.9% (6000 vs 3800), not distorted by 0-token fails
    assert "+57.9% total tokens" in md_text
    assert "-31.6% strong-model tokens" in md_text
    assert "N/A (0/1 completed)" in md_text

    with open(artifacts.csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cost_rows = [
        r for r in rows if r["metric"] == "estimated_cost_usd" and r["size"] == "small"
    ]
    assert len(cost_rows) == 2
    assert all(r["completed_runs"] == "1" for r in cost_rows)
    assert all(r["aggregation_scope"] == "completed_only" for r in cost_rows)


