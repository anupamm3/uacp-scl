"""Thin CLI wrapper script for running UACP benchmarks and generating reports."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from rich.console import Console  # noqa: E402

from uacp.adapters.registry import load_env  # noqa: E402
from uacp.benchmark.report import generate_benchmark_report, load_benchmark_results  # noqa: E402
from uacp.benchmark.runner import run_benchmark  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser supporting `run` and `report` subcommands."""
    parser = argparse.ArgumentParser(
        description="Run UACP single-agent vs multi-agent benchmark or regenerate reports."
    )
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Execute benchmark suite.")
    run_p.add_argument("--sizes", nargs="+", default=None, help="Sizes (small medium large)")
    run_p.add_argument("--repeats", type=int, default=None, help="Repeats per size")
    run_p.add_argument("--single-alias", default=None, help="Alias for single-agent baseline")
    run_p.add_argument("--alpha-alias", default=None, help="Alias for multi-agent Alpha")
    run_p.add_argument("--beta-alias", default=None, help="Alias for multi-agent Beta")
    run_p.add_argument("--yes", "-y", action="store_true", help="Confirm live run without prompt")
    run_p.add_argument("--max-calls", type=int, default=None, help="Maximum LLM calls cap")
    run_p.add_argument("--dry-run", action="store_true", help="Offline FakeAdapter dry run")
    run_p.add_argument("--config", default=None, help="Path to config/benchmark.yaml")
    run_p.add_argument("--output-dir", default="results", help="Results directory")

    rep_p = sub.add_parser("report", help="Regenerate report offline from saved JSON.")
    rep_p.add_argument(
        "--input",
        default="results/benchmark_results.json",
        help="Path to saved benchmark results JSON",
    )
    rep_p.add_argument("--output-dir", default=None, help="Output directory")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch benchmark run or report regeneration via uacp.benchmark."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list or args_list[0] not in ("run", "report", "-h", "--help"):
        args_list = ["run", *args_list]

    parser = build_parser()
    args = parser.parse_args(args_list)
    console = Console()

    if args.command == "report":
        in_path = Path(args.input)
        out_dir = Path(args.output_dir) if args.output_dir else in_path.parent
        loaded_bundle = load_benchmark_results(in_path)
        artifacts = generate_benchmark_report(loaded_bundle, output_dir=out_dir, console=console)
        if loaded_bundle.is_dry_run:
            console.print("\n[bold magenta]DRY RUN - NOT REAL RESULTS[/bold magenta]")
        console.print(f"[bold cyan]Verdict:[/bold cyan] {artifacts.verdict_summary}")
        return 0

    load_env()
    exit_code, bundle = asyncio.run(
        run_benchmark(
            sizes=args.sizes,
            repeats=args.repeats,
            single_alias=args.single_alias,
            alpha_alias=args.alpha_alias,
            beta_alias=args.beta_alias,
            yes=args.yes,
            max_calls=args.max_calls,
            dry_run=args.dry_run,
            config_path=args.config,
            output_dir=args.output_dir,
            console=console,
        )
    )
    if exit_code != 0 or bundle is None:
        return exit_code or 1

    artifacts = generate_benchmark_report(bundle, output_dir=args.output_dir, console=console)
    if bundle.is_dry_run:
        console.print("\n[bold magenta]DRY RUN - NOT REAL RESULTS[/bold magenta]")
    console.print(f"[bold cyan]Verdict:[/bold cyan] {artifacts.verdict_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
