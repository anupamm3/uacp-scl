"""End-to-end tests for complexity-based multi-agent task planning, division, and execution."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from uacp.adapters.fake_adapter import FakeAdapter
from uacp.cli import uacp_app
from uacp.runner.task_division_runner import (
    run_single_agent_baseline,
    run_task_division_pipeline,
)


@pytest.mark.asyncio
async def test_multi_agent_task_division_pipeline_e2e(tmp_path: Path) -> None:
    """Verify full end-to-end task decomposition, negotiation, execution, and merging."""
    db_file = tmp_path / "test_division_wb.db"

    exit_code, summary, plan = await run_task_division_pipeline(
        task_description="Execute quarterly financial audit and synthesize automated remediation",
        backend_type="sqlite",
        db_path=str(db_file),
        offline=True,
    )

    assert exit_code == 0
    assert plan is not None
    assert summary is not None

    # Verify DAG plan decomposition
    assert len(plan.subtasks) == 3
    assert plan.subtasks[0].complexity_score == 8
    assert plan.subtasks[1].complexity_score == 4
    assert plan.subtasks[2].complexity_score == 7

    # Verify complexity-based assignment distribution
    # Subtask 1 (score 8) and Subtask 3 (score 7) -> Alpha
    # Subtask 2 (score 4) -> Beta
    assert summary.subtasks_per_agent["alpha"] == 2
    assert summary.subtasks_per_agent["beta"] == 1
    assert summary.avg_complexity_per_agent["alpha"] >= 7.0
    assert summary.avg_complexity_per_agent["beta"] <= 5.0

    # Verify Whiteboard merge and completion rate
    assert summary.completion_rate == 1.0
    assert "=== Task Summary:" in summary.merged_output
    assert "TX-105" in summary.merged_output
    assert "mitigator.py" in summary.merged_output
    assert summary.total_hops >= 3


@pytest.mark.asyncio
async def test_task_division_vs_single_agent_baseline_comparison() -> None:
    """Compare multi-agent task division against single-agent monolithic baseline."""
    task_desc = "Audit ledger anomalies and generate Python fix script"

    # 1. Run single-agent monolithic baseline
    baseline_fake = FakeAdapter(
        script=[
            {
                "subtask_id": "single-agent-monolith",
                "status": "completed",
                "output": "Found duplicate and repaired entries directly in one step.",
                "confidence": 0.85,
                "notes": "Single-agent execution without specialization.",
            }
        ]
    )
    baseline_result = await run_single_agent_baseline(
        task=task_desc,
        adapter=baseline_fake,
        scl_path="examples/task_worker.scl",
    )
    assert baseline_result.passed_schema
    assert baseline_result.confidence == 0.85

    # 2. Run multi-agent division pipeline
    exit_code, summary, _plan = await run_task_division_pipeline(
        task_description=task_desc,
        backend_type="inmem",
        offline=True,
    )
    assert exit_code == 0
    assert summary is not None
    assert summary.total_subtasks == 3
    assert summary.completion_rate == 1.0
    # Multi-agent decomposes work across distinct specialized agents
    assert len(summary.subtasks_per_agent) == 2


def test_cli_divide_task_command_offline() -> None:
    """Test `uacp run divide-task --offline` executes cleanly via CliRunner."""
    runner = CliRunner()
    result = runner.invoke(
        uacp_app,
        [
            "run",
            "divide-task",
            "--offline",
            "--task",
            "Perform ledger audit and synthesize remediation code",
        ],
    )

    assert result.exit_code == 0
    assert "Decomposed Subtasks & Complexity Routing" in result.output
    assert "Task Division Performance Summary" in result.output
    assert "subtask-1" in result.output
    assert "subtask-2" in result.output
    assert "Total Subtasks: 3" in result.output
