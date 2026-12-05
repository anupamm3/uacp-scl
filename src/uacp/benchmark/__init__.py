"""UACP-SCL benchmark suite comparing single-agent and multi-agent task division."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _ensure_examples_importable() -> None:
    """Ensure repository root containing `examples/` is on sys.path for console entrypoints."""
    if importlib.util.find_spec("examples") is not None:
        return
    for start in (Path.cwd(), Path(__file__).resolve()):
        curr = start
        for _ in range(5):
            if (curr / "examples" / "data" / "make_ledger.py").is_file():
                if str(curr) not in sys.path:
                    sys.path.insert(0, str(curr))
                return
            curr = curr.parent


_ensure_examples_importable()

from uacp.benchmark.baseline import run_single_agent_benchmark  # noqa: E402
from uacp.benchmark.metrics import (  # noqa: E402
    BenchmarkRunMetrics,
    ModelTokenSummary,
    aggregate_call_usage,
    build_run_metrics,
    compute_active_time,
    compute_detection_metrics,
    compute_fix_rate,
    resolve_strongest_alias,
)
from uacp.benchmark.report import generate_benchmark_report, load_benchmark_results  # noqa: E402
from uacp.benchmark.runner import (  # noqa: E402
    BenchmarkConfig,
    BenchmarkResultsBundle,
    SizePreset,
    estimate_max_calls,
    load_benchmark_config,
    run_benchmark,
    save_benchmark_results,
)

__all__ = [
    "BenchmarkConfig",
    "BenchmarkResultsBundle",
    "BenchmarkRunMetrics",
    "ModelTokenSummary",
    "SizePreset",
    "aggregate_call_usage",
    "build_run_metrics",
    "compute_active_time",
    "compute_detection_metrics",
    "compute_fix_rate",
    "estimate_max_calls",
    "generate_benchmark_report",
    "load_benchmark_config",
    "load_benchmark_results",
    "resolve_strongest_alias",
    "run_benchmark",
    "run_single_agent_benchmark",
    "save_benchmark_results",
]
