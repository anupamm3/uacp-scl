"""UACP and SCL command-line interface powered by Typer and Rich."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.tree import Tree

from uacp.adapters.base import Adapter, CompiledRequest, LLMResult, Message
from uacp.adapters.enforcer import OutputViolation, invoke_with_repair
from uacp.adapters.fake_adapter import FakeAdapter
from uacp.adapters.registry import get_adapter, load_env
from uacp.scl.ast import Document
from uacp.scl.ast import Output as SCLOutput
from uacp.scl.context import RuntimeContext, bind
from uacp.scl.errors import SCLSyntaxError, format_source_caret
from uacp.scl.parser import parse
from uacp.scl.validate import validate

console = Console()

scl_app = typer.Typer(
    name="scl",
    help="Semantic Context Layer (SCL) command-line interface.",
    no_args_is_help=True,
)
uacp_app = typer.Typer(
    name="uacp",
    help="Unified Agent Communication Protocol (UACP) command-line interface.",
    no_args_is_help=True,
)
uacp_app.add_typer(scl_app, name="scl")

run_app = typer.Typer(
    name="run",
    help="Execute UACP multi-agent workflows, challenges, and demos.",
    no_args_is_help=True,
)
uacp_app.add_typer(run_app, name="run")

benchmark_app = typer.Typer(
    name="benchmark",
    help="Benchmark single-agent vs multi-agent task division and generate reports.",
    no_args_is_help=True,
)
uacp_app.add_typer(benchmark_app, name="benchmark")

# Backward compatibility alias
app = scl_app

_SENSITIVE_KEY_SUBSTRINGS = (
    "key",
    "token",
    "secret",
    "auth",
    "credential",
    "password",
    "api_key",
)


def _sanitize_for_display(obj: Any, max_str_len: int = 200) -> Any:
    """Recursively mask API keys/secrets and truncate long string payloads for display."""
    if isinstance(obj, dict):
        sanitized: dict[str, Any] = {}
        for k, v in obj.items():
            k_lower = str(k).lower()
            if any(sub in k_lower for sub in _SENSITIVE_KEY_SUBSTRINGS):
                sanitized[k] = "***REDACTED***"
            else:
                sanitized[k] = _sanitize_for_display(v, max_str_len)
        return sanitized
    if isinstance(obj, list):
        return [_sanitize_for_display(item, max_str_len) for item in obj]
    if isinstance(obj, str):
        if len(obj) > 20 and (
            obj.startswith("AIzaSy") or obj.startswith("gsk_") or obj.startswith("sk-")
        ):
            return "***REDACTED***"
        if len(obj) > max_str_len:
            return obj[:max_str_len] + f"... [truncated {len(obj) - max_str_len} chars]"
        return obj
    return obj


def _build_ast_tree(doc: Document) -> Tree:
    """Construct a hierarchical Rich Tree visualization for an SCL Document AST."""
    root = Tree(f"[bold cyan]Document[/bold cyan] (version={doc.version or 'none'})")

    # Identity
    id_label = f'[bold green]Identity[/bold green] (profile="{doc.identity.profile}"'
    if doc.identity.tone:
        id_label += f', tone="{doc.identity.tone}"'
    id_label += ")"
    id_node = root.add(id_label)
    body_snippet = doc.identity.body.strip()
    if len(body_snippet) > 80:
        body_snippet = body_snippet[:77] + "..."
    id_node.add(f"[dim]{body_snippet}[/dim]")

    # Variables
    if doc.variables:
        vars_node = root.add(f"[bold yellow]Variables[/bold yellow] ({len(doc.variables)})")
        for v in doc.variables:
            var_label = f'[yellow]{v.name}[/yellow] (source="{v.source}", type="{v.type}")'
            v_branch = vars_node.add(var_label)
            if v.template:
                tmpl = v.template.strip()
                if len(tmpl) > 60:
                    tmpl = tmpl[:57] + "..."
                v_branch.add(f"[dim]template: {tmpl}[/dim]")

    # Examples
    if doc.examples:
        exs_node = root.add(f"[bold magenta]Examples[/bold magenta] ({len(doc.examples)})")
        for i, ex in enumerate(doc.examples, start=1):
            ex_branch = exs_node.add(f"[magenta]Example {i}[/magenta] (pair={ex.pair})")
            in_snip = ex.input.strip().replace("\n", " ")
            if len(in_snip) > 50:
                in_snip = in_snip[:47] + "..."
            ex_branch.add(f"[cyan]input:[/cyan] {in_snip}")
            out_snip = ex.output.strip().replace("\n", " ")
            if len(out_snip) > 50:
                out_snip = out_snip[:47] + "..."
            ex_branch.add(f"[green]output:[/green] {out_snip}")

    # Output
    if doc.output:
        out_label = (
            f'[bold blue]Output[/bold blue] (format="{doc.output.format}", '
            f"strict={doc.output.strict})"
        )
        out_node = root.add(out_label)
        if doc.output.schema:
            out_node.add(f"[dim]schema keys: {list(doc.output.schema.keys())}[/dim]")
        elif doc.output.body.strip():
            b_snip = doc.output.body.strip().replace("\n", " ")
            if len(b_snip) > 60:
                b_snip = b_snip[:57] + "..."
            out_node.add(f"[dim]{b_snip}[/dim]")

    return root


class TrackingAdapter:
    """Delegating wrapper around an Adapter that accumulates token usage and call counts."""

    def __init__(self, inner: Adapter) -> None:
        self.inner = inner
        self.invocations = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    @property
    def capabilities(self) -> Any:
        return self.inner.capabilities

    @property
    def name(self) -> str:
        return self.inner.name

    def compile(self, bound_doc: Any, user_message: Any) -> CompiledRequest:
        return self.inner.compile(bound_doc, user_message)

    async def invoke(self, request: Any) -> LLMResult:
        self.invocations += 1
        if hasattr(request, "messages") and isinstance(request.messages, list):
            request.messages = [
                Message(role=m["role"], content=m["content"])
                if isinstance(m, dict) and "role" in m and "content" in m
                else m
                for m in request.messages
            ]
        result = await self.inner.invoke(request)
        if hasattr(result, "usage") and result.usage:
            self.total_input_tokens += getattr(result.usage, "input_tokens", 0)
            self.total_output_tokens += getattr(result.usage, "output_tokens", 0)
        return result


@scl_app.command("lint")
def lint_cmd(
    file: Annotated[
        Path,
        typer.Argument(
            help="Path to SCL file to lint",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Treat warnings as errors"),
    ] = False,
) -> None:
    """Parse + validate an SCL file and display diagnostics with line, column, and caret."""
    source = file.read_text(encoding="utf-8")
    try:
        doc = parse(source, source_name=str(file), store_spans=True)
    except SCLSyntaxError as exc:
        console.print(
            f"[bold red]Syntax Error:[/bold red] {exc.message} at line {exc.line}, col {exc.col}"
        )
        console.print(format_source_caret(source, exc.line, exc.col))
        if exc.hint:
            console.print(f"[dim]Hint: {exc.hint}[/dim]")
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        console.print(f"[bold red]Error parsing file:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    diagnostics = validate(doc)
    has_errors = any(d.severity == "error" for d in diagnostics)
    has_warnings = any(d.severity == "warning" for d in diagnostics)

    if not diagnostics:
        console.print(f"[bold green]✓[/bold green] {file} passed linting.")
        return

    for diag in diagnostics:
        color = "red" if diag.severity == "error" else "yellow"
        console.print(
            f"[bold {color}][{diag.severity.upper()}][/bold {color}] "
            f"line {diag.line}, col {diag.col}: {diag.message}"
        )
        console.print(format_source_caret(source, diag.line, diag.col))
        if diag.hint:
            console.print(f"[dim]Hint: {diag.hint}[/dim]")

    if has_errors or (strict and has_warnings):
        raise typer.Exit(code=1)


@scl_app.command("ast")
def ast_cmd(
    file: Annotated[
        Path,
        typer.Argument(
            help="Path to SCL file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print the AST as JSON"),
    ] = False,
) -> None:
    """Print the parsed SCL AST as a Rich tree or formatted JSON."""
    source = file.read_text(encoding="utf-8")
    try:
        doc = parse(source, source_name=str(file), store_spans=True)
    except SCLSyntaxError as exc:
        console.print(f"[bold red]Syntax Error:[/bold red] {exc.message}")
        console.print(format_source_caret(source, exc.line, exc.col))
        raise typer.Exit(code=1) from exc

    if as_json:
        console.print_json(doc.model_dump_json(indent=2))
    else:
        tree = _build_ast_tree(doc)
        console.print(tree)


@scl_app.command("compile")
def compile_cmd(
    file: Annotated[
        Path,
        typer.Argument(
            help="Path to SCL file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    alias: Annotated[
        str,
        typer.Option(
            "--alias",
            "-a",
            help="Model alias name from configuration",
        ),
    ],
    data: Annotated[
        Path,
        typer.Option(
            "--data",
            "-d",
            help="Path to JSON data file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    user_message: Annotated[
        str,
        typer.Option(
            "--user-message",
            "-u",
            help="Optional user message prompt",
        ),
    ] = "",
) -> None:
    """Bind data and compile for adapter alias without executing network calls."""
    load_env()
    source = file.read_text(encoding="utf-8")
    try:
        doc = parse(source, source_name=str(file))
    except SCLSyntaxError as exc:
        console.print(f"[bold red]Syntax Error:[/bold red] {exc.message}")
        raise typer.Exit(code=1) from exc

    try:
        data_payload = json.loads(data.read_text(encoding="utf-8"))
    except Exception as exc:
        console.print(f"[bold red]Error reading data JSON:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    ctx = RuntimeContext(data_payload)
    try:
        bound_doc = bind(doc, ctx)
    except Exception as exc:
        console.print(f"[bold red]Binding Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    try:
        adapter = get_adapter(alias)
    except Exception as exc:
        console.print(f"[bold red]Adapter Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    compiled_req = adapter.compile(bound_doc, user_message)
    sanitized = _sanitize_for_display(compiled_req.model_dump())
    console.print_json(json.dumps(sanitized))


@scl_app.command("run")
def run_cmd(
    file: Annotated[
        Path,
        typer.Argument(
            help="Path to SCL file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    alias: Annotated[
        str,
        typer.Option(
            "--alias",
            "-a",
            help="Model alias name from configuration",
        ),
    ],
    data: Annotated[
        Path,
        typer.Option(
            "--data",
            "-d",
            help="Path to JSON data file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    user_message: Annotated[
        str,
        typer.Option(
            "--user-message",
            "-u",
            help="User message prompt",
        ),
    ],
) -> None:
    """Compile, invoke through invoke_with_repair, and print result and metrics."""
    load_env()
    source = file.read_text(encoding="utf-8")
    try:
        doc = parse(source, source_name=str(file))
    except SCLSyntaxError as exc:
        console.print(f"[bold red]Syntax Error:[/bold red] {exc.message}")
        raise typer.Exit(code=1) from exc

    try:
        data_payload = json.loads(data.read_text(encoding="utf-8"))
    except Exception as exc:
        console.print(f"[bold red]Error reading data JSON:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    ctx = RuntimeContext(data_payload)
    try:
        bound_doc = bind(doc, ctx)
    except Exception as exc:
        console.print(f"[bold red]Binding Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    try:
        adapter = get_adapter(alias)
    except Exception as exc:
        console.print(f"[bold red]Adapter Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if isinstance(adapter, FakeAdapter) and not adapter.script:
        if doc.examples:
            adapter.script = [doc.examples[0].output]
        elif doc.output and doc.output.format == "json_schema":
            adapter.script = ["{}"]
        else:
            adapter.script = ["OK"]

    compiled_req = adapter.compile(bound_doc, user_message)
    tracker = TrackingAdapter(adapter)
    output_node = (
        doc.output
        if doc.output is not None
        else SCLOutput(format="markdown", strict=False, body="")
    )

    try:
        result = asyncio.run(invoke_with_repair(tracker, compiled_req, output_node))
    except OutputViolation as exc:
        console.print(f"[bold red]Output Violation:[/bold red] {exc}")
        console.print(f"Repairs: {max(0, tracker.invocations - 1)}")
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        console.print(f"[bold red]Invocation Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    # Print parsed result
    if isinstance(result, (dict, list)):
        console.print_json(json.dumps(result))
    else:
        console.print(str(result))

    repairs = max(0, tracker.invocations - 1)
    console.print(f"[bold cyan]Input tokens:[/bold cyan] {tracker.total_input_tokens}")
    console.print(f"[bold cyan]Output tokens:[/bold cyan] {tracker.total_output_tokens}")
    console.print(f"[bold cyan]Repairs:[/bold cyan] {repairs}")


@run_app.command("validation-challenge")
def run_validation_challenge_cmd(
    alpha: Annotated[
        str,
        typer.Option("--alpha", help="Model alias for Agent Alpha (default: 'alpha_default')"),
    ] = "alpha_default",
    beta: Annotated[
        str,
        typer.Option("--beta", help="Model alias for Agent Beta (default: 'beta_default')"),
    ] = "beta_default",
    backend: Annotated[
        str,
        typer.Option("--backend", help="Whiteboard backend: 'inmem' or 'sqlite'"),
    ] = "inmem",
    replay: Annotated[
        Path | None,
        typer.Option("--replay", help="Path to pre-recorded JSON file for offline replay"),
    ] = None,
    record: Annotated[
        Path | None,
        typer.Option("--record", help="Path to save recorded LLM interactions for later replay"),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option(
            "--offline",
            help="Run offline using built-in recorded fixtures (no API keys or internet needed)",
        ),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Automatically confirm quota warning for live runs"),
    ] = False,
    metrics_out: Annotated[
        Path | None,
        typer.Option("--metrics-out", help="Optional path to write run metrics JSON"),
    ] = None,
) -> None:
    """Execute the end-to-end multi-agent forensic validation challenge."""
    load_env()
    from uacp.runner.validation_challenge import run_validation_challenge

    exit_code, _, _ = asyncio.run(
        run_validation_challenge(
            alpha_alias=alpha,
            beta_alias=beta,
            backend_type=backend,
            replay_file=replay,
            record_file=record,
            offline=offline,
            yes=yes,
            metrics_out=metrics_out,
            console=console,
        )
    )
    if exit_code != 0:
        raise typer.Exit(code=exit_code)


@run_app.command("loop-demo")
def run_loop_demo_cmd(
    max_hops: Annotated[
        int,
        typer.Option("--max-hops", help="Circuit breaker hop ceiling (default: 5)"),
    ] = 5,
    backend: Annotated[
        str,
        typer.Option("--backend", help="Whiteboard backend: 'inmem' or 'sqlite'"),
    ] = "inmem",
) -> None:
    """Demonstrate circuit breaker halting runaway multi-agent delegation at hop 5."""
    load_env()
    from uacp.runner.loop_demo import run_loop_demo

    exit_code = asyncio.run(
        run_loop_demo(
            max_hops=max_hops,
            backend_type=backend,
            console=console,
        )
    )
    if exit_code != 0:
        raise typer.Exit(code=exit_code)


@run_app.command("divide-task")
def run_divide_task_cmd(
    task: Annotated[
        str,
        typer.Option(
            "--task",
            "-t",
            help="High-level complex task description to decompose and execute",
        ),
    ] = "Perform comprehensive financial fraud audit and automated remediation",
    alpha: Annotated[
        str,
        typer.Option("--alpha", help="Model alias for Alpha (planning & high-reasoning agent)"),
    ] = "alpha_default",
    beta: Annotated[
        str,
        typer.Option("--beta", help="Model alias for Beta (execution & fast agent)"),
    ] = "beta_default",
    backend: Annotated[
        str,
        typer.Option("--backend", help="Whiteboard backend: 'inmem' or 'sqlite'"),
    ] = "inmem",
    db_path: Annotated[
        str,
        typer.Option("--db-path", help="Path to SQLite whiteboard database"),
    ] = "uacp_whiteboard.db",
    offline: Annotated[
        bool,
        typer.Option(
            "--offline",
            help="Run offline using deterministic mock adapters (no API keys or network)",
        ),
    ] = False,
    record: Annotated[
        Path | None,
        typer.Option("--record", help="Record live API requests/responses to JSON file"),
    ] = None,
    replay: Annotated[
        Path | None,
        typer.Option("--replay", help="Replay recorded LLM responses from JSON file"),
    ] = None,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Automatically confirm quota warning for live runs"),
    ] = False,
) -> None:
    """Decompose a complex task, negotiate complexity assignments, execute subtasks, and merge."""
    load_env()
    from rich.table import Table

    from uacp.runner.task_division_runner import run_task_division_pipeline

    exit_code, summary, plan = asyncio.run(
        run_task_division_pipeline(
            task_description=task,
            alpha_alias=alpha,
            beta_alias=beta,
            backend_type=backend,
            db_path=db_path,
            offline=offline,
            replay_file=replay,
            record_file=record,
            yes=yes,
            console=console,
        )
    )

    if plan:
        table = Table(
            title="Decomposed Subtasks & Complexity Routing", header_style="bold magenta"
        )
        table.add_column("Subtask ID", style="bold cyan")
        table.add_column("Title", style="white")
        table.add_column("Score", justify="right")
        table.add_column("Tier", style="yellow")
        table.add_column("Assigned Agent", style="green")
        table.add_column("Dependencies", style="dim")

        for st in plan.subtasks:
            deps_str = ", ".join(st.depends_on) if st.depends_on else "-"
            table.add_row(
                st.id,
                st.title,
                str(st.complexity_score),
                st.complexity_tier.upper(),
                st.proposed_assignee,
                deps_str,
            )
        console.print(table)

    if summary:
        console.print("\n[bold cyan]Task Division Performance Summary[/bold cyan]")
        console.print(f"  • Total Subtasks: {summary.total_subtasks}")
        console.print(f"  • Subtasks per Agent: {summary.subtasks_per_agent}")
        console.print(f"  • Avg Complexity per Agent: {summary.avg_complexity_per_agent}")
        console.print(f"  • Negotiation Rounds: {summary.negotiation_rounds}")
        console.print(f"  • Total UACP Hops: {summary.total_hops}")
        console.print(f"  • Completion Rate: {summary.completion_rate * 100:.1f}%")
        console.print(f"  • Wall Time: {summary.wall_time_seconds:.2f}s")

    if exit_code != 0:
        raise typer.Exit(code=exit_code)


@uacp_app.command("serve")
def serve_cmd(
    host: Annotated[str, typer.Option("--host", help="Host interface to bind")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Port to listen on")] = 8000,
    db_path: Annotated[
        str,
        typer.Option("--db-path", help="Path to SQLite whiteboard database"),
    ] = "uacp_whiteboard.db",
) -> None:
    """Start the UACP FastAPI HTTP server backed by SQLite Whiteboard."""
    load_env()
    import uvicorn

    from uacp.memory.whiteboard.sqlite_backend import SqliteWhiteboardBackend
    from uacp.protocol.capabilities import CapabilityRegistry
    from uacp.protocol.router import Router
    from uacp.protocol.transport.inproc import InProcessTransport
    from uacp.server.app import create_app

    whiteboard = SqliteWhiteboardBackend(db_path)
    registry = CapabilityRegistry()
    transport = InProcessTransport()
    router = Router(whiteboard=whiteboard, transport=transport, registry=registry)
    app = create_app(router=router, whiteboard=whiteboard, registry=registry)
    console.print(
        f"[bold green]Starting UACP server on {host}:{port} with db '{db_path}'[/bold green]"
    )
    uvicorn.run(app, host=host, port=port)


agent_app = typer.Typer(
    name="agent",
    help="Manage and run remote UACP agents.",
    no_args_is_help=True,
)
uacp_app.add_typer(agent_app, name="agent")


@agent_app.command("run")
def agent_run_cmd(
    agent_type: Annotated[str, typer.Argument(help="Agent type: 'alpha' or 'beta'")],
    server: Annotated[
        str,
        typer.Option("--server", help="URL of the UACP server (e.g. http://127.0.0.1:8000)"),
    ],
    alias: Annotated[str | None, typer.Option("--alias", help="Model alias override")] = None,
    db_path: Annotated[
        str,
        typer.Option("--db-path", help="Path to SQLite whiteboard database"),
    ] = "uacp_whiteboard.db",
) -> None:
    """Wire specified agent (alpha or beta) to communicate with server over HTTPTransport."""
    load_env()
    import httpx

    from uacp.adapters.registry import get_adapter
    from uacp.agents.alpha_research import AlphaResearchAgent
    from uacp.agents.beta_execution import BetaExecutionAgent
    from uacp.memory.whiteboard.client import WhiteboardClient
    from uacp.memory.whiteboard.sqlite_backend import SqliteWhiteboardBackend
    from uacp.protocol.capabilities import build_agent_card
    from uacp.protocol.router import Router
    from uacp.protocol.transport.http import HTTPTransport

    agent_norm = agent_type.strip().lower()
    if agent_norm not in ("alpha", "beta"):
        console.print(
            f"[bold red]Unknown agent type '{agent_type}'. Must be 'alpha' or 'beta'.[/bold red]"
        )
        raise typer.Exit(code=1)

    model_alias = alias or (f"{agent_norm}_default")
    adapter = get_adapter(model_alias)
    whiteboard = SqliteWhiteboardBackend(db_path)
    transport = HTTPTransport(endpoint=server)
    router = Router(whiteboard=whiteboard, transport=transport)

    if agent_norm == "alpha":
        AlphaResearchAgent(
            agent_id="alpha",
            adapter=adapter,
            whiteboard=WhiteboardClient(whiteboard, session_id="cli-session", author="alpha"),
            router=router,
        )
        card = build_agent_card(AlphaResearchAgent, agent_id="alpha")
    else:
        BetaExecutionAgent(
            agent_id="beta",
            adapter=adapter,
            whiteboard=WhiteboardClient(whiteboard, session_id="cli-session", author="beta"),
            router=router,
        )
        card = build_agent_card(BetaExecutionAgent, agent_id="beta")

    # Register agent card with server
    target_url = f"{server.rstrip('/')}/agents"
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(target_url, json=card.model_dump())
            if resp.status_code == 200:
                console.print(
                    f"[bold green]Registered {agent_norm} card with server {server}[/bold green]"
                )
            else:
                console.print(
                    f"[yellow]Warning: registration at {target_url} returned "
                    f"{resp.status_code}[/yellow]"
                )
    except Exception as exc:
        console.print(f"[yellow]Warning: could not register with server {server}: {exc}[/yellow]")

    console.print(
        f"[bold green]Agent '{agent_norm}' running connected to {server} "
        f"(db: {db_path})[/bold green]"
    )


@uacp_app.command("trace")
def uacp_trace(
    session_id: Annotated[
        str,
        typer.Argument(help="Session ID to inspect for execution spans and quota usage"),
    ] = "",
    backend: Annotated[
        str,
        typer.Option("--backend", "-b", help="Whiteboard backend: 'sqlite' or 'inmem'"),
    ] = "sqlite",
    db_path: Annotated[
        str,
        typer.Option("--db-path", help="Path to SQLite whiteboard database"),
    ] = "uacp_whiteboard.db",
    jsonl: Annotated[
        str | None,
        typer.Option("--jsonl", "-j", help="Path to JSONL file containing trace spans"),
    ] = None,
) -> None:
    """Inspect and render nested execution spans and quota utilization for a session."""
    from uacp.memory.whiteboard.base import WhiteboardBackend
    from uacp.memory.whiteboard.inmem_backend import InMemoryWhiteboardBackend
    from uacp.memory.whiteboard.sqlite_backend import SqliteWhiteboardBackend
    from uacp.observability.quota import QuotaReporter
    from uacp.observability.tracing import (
        Span,
        build_span_hierarchy,
        load_spans_from_jsonl,
        load_spans_from_whiteboard_events,
    )

    spans: list[Span] = []
    events: list[Any] = []

    if jsonl:
        spans = load_spans_from_jsonl(jsonl)
    else:
        if not session_id:
            console.print(
                "[bold red]Error: session_id is required when --jsonl is not provided.[/bold red]"
            )
            raise typer.Exit(code=1)

        wb: WhiteboardBackend
        if backend.strip().lower() == "inmem":
            wb = InMemoryWhiteboardBackend()
        else:
            wb = SqliteWhiteboardBackend(db_path)

        try:
            events = asyncio.run(wb.events(session_id))
            spans = load_spans_from_whiteboard_events(events)
        except Exception as exc:
            console.print(f"[bold red]Failed to retrieve session events: {exc}[/bold red]")
            raise typer.Exit(code=1) from exc

    if not spans:
        target_name = session_id or jsonl
        console.print(f"[yellow]No trace spans found for session '{target_name}'.[/yellow]")
    else:
        display_title = f"Trace Session: {session_id or jsonl}"
        tree = Tree(f"[bold blue]{display_title}[/bold blue]")
        roots = build_span_hierarchy(spans)

        def _add_nodes(parent_tree: Tree, nodes: list[dict[str, Any]]) -> None:
            for node in nodes:
                s: Span = node["span"]
                icon = "[green]✓[/green]" if s.status == "ok" else "[red]✗[/red]"
                dur = f"({s.duration_ms:.2f}ms)" if s.duration_ms is not None else ""
                attrs = [f"{k}={v}" for k, v in list(s.attributes.items())[:3]]
                attr_text = f" [dim][{', '.join(attrs)}][/dim]" if attrs else ""
                err_text = f" [bold red]({s.error})[/bold red]" if s.error else ""
                label = f"{icon} [bold]{s.name}[/bold] {dur}{attr_text}{err_text}"
                child_tree = parent_tree.add(label)
                _add_nodes(child_tree, node["children"])

        _add_nodes(tree, roots)
        console.print(tree)

    # Quota report
    reporter = QuotaReporter()
    if events:
        reporter.extract_from_events(events)
    for s in spans:
        if s.name == "adapter.invoke":
            alias = s.attributes.get("alias") or s.attributes.get("provider") or "alpha_default"
            in_tok = int(s.attributes.get("input_tokens", 0))
            out_tok = int(s.attributes.get("output_tokens", 0))
            reporter.record_usage(alias, input_tokens=in_tok, output_tokens=out_tok, requests=1)

    all_reports = reporter.get_all_reports()
    active_reports = [r for r in all_reports if r.requests_used > 0]
    if active_reports:
        console.print("\n[bold cyan]API Quota Utilization[/bold cyan]")
        for r in active_reports:
            warn_str = (
                f" [bold yellow]⚠️  {', '.join(r.warnings)}[/bold yellow]" if r.is_warning else ""
            )
            pct_info = f"(RPM: {r.rpm_percent}%, TPM: {r.tpm_percent}%, Daily: {r.daily_percent}%)"
            console.print(
                f"  • [bold]{r.alias}[/bold] ({r.provider}): "
                f"{r.requests_used} reqs, {r.tokens_used} tokens {pct_info}{warn_str}"
            )


def _normalize_benchmark_sizes(
    sizes: list[str] | None,
    extra_sizes: list[str] | None,
) -> list[str] | None:
    """Flatten --sizes values supporting repeated flags, commas, or space-separated args."""
    combined: list[str] = []
    for group in (sizes, extra_sizes):
        if not group:
            continue
        for item in group:
            for token in str(item).replace(",", " ").split():
                if token.strip():
                    combined.append(token.strip())
    return combined or None


@benchmark_app.command("run")
def benchmark_run_cmd(
    sizes: Annotated[
        list[str] | None,
        typer.Option(
            "--sizes",
            help="Dataset size preset(s) from config/benchmark.yaml (e.g., small medium large)",
        ),
    ] = None,
    extra_sizes: Annotated[
        list[str] | None,
        typer.Argument(hidden=True),
    ] = None,
    repeats: Annotated[
        int | None,
        typer.Option("--repeats", min=1, help="Number of repeats per size (default from config)"),
    ] = None,
    single_alias: Annotated[
        str | None,
        typer.Option(
            "--single-alias",
            help="Model alias for single-agent baseline (default: highest complexity_level)",
        ),
    ] = None,
    alpha_alias: Annotated[
        str | None,
        typer.Option("--alpha-alias", help="Model alias for multi-agent Alpha"),
    ] = None,
    beta_alias: Annotated[
        str | None,
        typer.Option("--beta-alias", help="Model alias for multi-agent Beta"),
    ] = None,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Confirm live API call estimate without prompt"),
    ] = False,
    max_calls: Annotated[
        int | None,
        typer.Option("--max-calls", min=1, help="Hard cap on total LLM calls across the run"),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Use FakeAdapter only; labels and saves all outputs as DRYRUN_*",
        ),
    ] = False,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Path to benchmark configuration YAML"),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory for benchmark results and reports"),
    ] = Path("results"),
) -> None:
    """Run single-agent vs multi-agent benchmark and generate summary, CSV, and charts."""
    load_env()
    from uacp.benchmark.report import generate_benchmark_report
    from uacp.benchmark.runner import run_benchmark

    normalized_sizes = _normalize_benchmark_sizes(sizes, extra_sizes)
    try:
        exit_code, bundle = asyncio.run(
            run_benchmark(
                sizes=normalized_sizes,
                repeats=repeats,
                single_alias=single_alias,
                alpha_alias=alpha_alias,
                beta_alias=beta_alias,
                yes=yes,
                max_calls=max_calls,
                dry_run=dry_run,
                config_path=config,
                output_dir=output_dir,
                console=console,
            )
        )
    except Exception as exc:
        console.print(f"[bold red]Benchmark error: {exc}[/bold red]")
        raise typer.Exit(code=1) from exc

    if exit_code != 0 or bundle is None:
        raise typer.Exit(code=exit_code or 1)

    artifacts = generate_benchmark_report(bundle, output_dir=output_dir, console=console)
    if bundle.is_dry_run:
        console.print("\n[bold magenta]DRY RUN - NOT REAL RESULTS[/bold magenta]")
    console.print(f"[bold cyan]Verdict:[/bold cyan] {artifacts.verdict_summary}")


@benchmark_app.command("report")
def benchmark_report_cmd(
    input_file: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help="Path to saved benchmark_results.json (or DRYRUN_*.json)",
        ),
    ] = Path("results/benchmark_results.json"),
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Output directory (defaults to input file's directory)"),
    ] = None,
) -> None:
    """Regenerate Markdown summary, CSV, verdict, and PNG charts offline from saved JSON."""
    from uacp.benchmark.report import generate_benchmark_report, load_benchmark_results

    if not input_file.is_file():
        console.print(f"[bold red]Results file not found: {input_file}[/bold red]")
        raise typer.Exit(code=1)

    target_dir = output_dir if output_dir is not None else input_file.parent
    bundle = load_benchmark_results(input_file)
    artifacts = generate_benchmark_report(bundle, output_dir=target_dir, console=console)
    if bundle.is_dry_run:
        console.print("\n[bold magenta]DRY RUN - NOT REAL RESULTS[/bold magenta]")
    console.print(f"[bold cyan]Verdict:[/bold cyan] {artifacts.verdict_summary}")




