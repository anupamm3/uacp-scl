"""UACP-SCL Streamlit Dashboard: Task Division & Benchmark Comparison.

Single-page, one-task-box, three-tab interface:
1. Run a task: 4-stage live progress (Plan, Assign, Execute, Merge), difficulty
   adjustments (1-5), candidate selection rationale, hop counter/timeline,
   merged output, and per-agent metrics.
2. Multi-agent vs single-agent: Benchmark metrics, st.bar_chart plots, computed
   verdict from uacp.benchmark.report, and confirmed 1-run live comparison.
3. How it works: Pipeline flow and 1-5 difficulty rubric from config.

Usage:
    streamlit run frontend/app.py
"""

# ruff: noqa: E402

from __future__ import annotations

import asyncio
import concurrent.futures
import queue
import sys
from pathlib import Path
from typing import Any

import streamlit as st  # type: ignore[import-not-found]

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from frontend.helpers import (
    build_benchmark_chart_data,
    build_benchmark_comparison_rows,
    build_rubric_table_rows,
    build_stage_detail_text,
    estimate_live_comparison_calls,
    get_benchmark_metadata,
    get_benchmark_verdict,
    get_example_tasks,
    get_live_mode_status,
    get_registry_agents,
    get_task_division_max_hops,
    load_benchmark_bundle_safe,
    load_decision_rules,
    render_agent_card_html,
    render_stage_status_html,
    resolve_benchmark_results_path,
    resolve_repo_path,
    run_single_live_comparison,
    run_task_pipeline_stages,
)

# ── Page Configuration & Light Slate & Indigo Theme CSS ─────────────────────

st.set_page_config(
    page_title="UACP-SCL Task Division & Benchmark",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Executive Light Slate & Indigo palette */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    [data-testid="stHeader"] {
        background-color: rgba(248, 250, 252, 0.92);
        border-bottom: 1px solid #E2E8F0;
    }
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child {
        background-color: #F1F5F9;
        color: #0F172A;
        border-right: 1px solid #E2E8F0;
    }
    h1, h2, h3, h4 {
        color: #0F172A;
        letter-spacing: -0.01em;
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label {
        color: #0F172A;
    }
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label {
        font-weight: 600;
        color: #334155;
    }
    [data-testid="stCaptionContainer"] p {
        color: #475569;
    }

    /* Inline code & code blocks: clean slate pills instead of dark/green boxes */
    code,
    .stMarkdown code,
    [data-testid="stMarkdownContainer"] code {
        background-color: #F1F5F9 !important;
        color: #1E293B !important;
        border: 1px solid #E2E8F0;
        border-radius: 5px;
        padding: 0.1rem 0.35rem;
        font-size: 0.86em;
    }
    pre,
    [data-testid="stCodeBlock"] {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 8px !important;
    }

    /* Crisp white inputs, selects, and text areas with Slate borders & Indigo focus */
    textarea,
    input[type="text"],
    [data-baseweb="textarea"],
    [data-baseweb="textarea"] > div,
    [data-baseweb="input"],
    [data-baseweb="input"] > div,
    [data-baseweb="base-input"],
    [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-color: #CBD5E1 !important;
        border-radius: 8px !important;
        box-shadow: none !important;
    }
    [data-baseweb="textarea"],
    [data-baseweb="input"],
    [data-baseweb="select"] > div {
        border: 1px solid #CBD5E1 !important;
    }
    textarea,
    input[type="text"],
    [data-baseweb="select"] span,
    [data-baseweb="select"] div,
    [data-baseweb="select"] input {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
    }
    textarea::placeholder,
    input::placeholder {
        color: #64748B !important;
        -webkit-text-fill-color: #64748B !important;
    }
    textarea:focus,
    [data-baseweb="textarea"]:focus-within,
    [data-baseweb="input"]:focus-within,
    [data-baseweb="select"] > div:focus-within {
        border-color: #2563EB !important;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14) !important;
    }
    [data-baseweb="select"] svg {
        fill: #475569 !important;
        color: #475569 !important;
    }

    /* High-contrast dropdown popover & listbox options */
    [data-baseweb="popover"],
    [data-baseweb="popover"] > div,
    ul[role="listbox"],
    [role="listbox"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.10),
                    0 4px 10px -4px rgba(15, 23, 42, 0.06) !important;
    }
    li[role="option"],
    [role="option"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    li[role="option"] *,
    [role="option"] * {
        color: inherit !important;
    }
    li[role="option"]:hover,
    [role="option"]:hover,
    li[role="option"][data-highlighted="true"] {
        background-color: #EFF6FF !important;
        color: #0F172A !important;
    }
    li[role="option"][aria-selected="true"],
    [role="option"][aria-selected="true"] {
        background-color: #DBEAFE !important;
        color: #1D4ED8 !important;
        font-weight: 600 !important;
    }

    /* Primary & secondary buttons */
    button[kind="primary"],
    [data-testid="baseButton-primary"],
    [data-testid="stBaseButton-primary"] {
        background-color: #2563EB !important;
        border: 1px solid #2563EB !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.45rem 1.15rem !important;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    button[kind="primary"] *,
    [data-testid="baseButton-primary"] *,
    [data-testid="stBaseButton-primary"] * {
        color: #FFFFFF !important;
    }
    button[kind="primary"]:hover,
    button[kind="primary"]:focus-visible,
    [data-testid="baseButton-primary"]:hover,
    [data-testid="baseButton-primary"]:focus-visible,
    [data-testid="stBaseButton-primary"]:hover,
    [data-testid="stBaseButton-primary"]:focus-visible {
        background-color: #1D4ED8 !important;
        border-color: #1D4ED8 !important;
        color: #FFFFFF !important;
    }
    button[kind="secondary"],
    [data-testid="baseButton-secondary"],
    [data-testid="stBaseButton-secondary"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        color: #0F172A !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
    }
    button[kind="secondary"]:hover,
    [data-testid="baseButton-secondary"]:hover,
    [data-testid="stBaseButton-secondary"]:hover {
        background-color: #F8FAFC !important;
        border-color: #94A3B8 !important;
    }

    /* Navigation tabs */
    [data-baseweb="tab-list"] {
        border-bottom: 1px solid #E2E8F0;
        gap: 6px;
    }
    button[data-baseweb="tab"] {
        color: #475569 !important;
        font-weight: 500 !important;
        background-color: transparent !important;
        padding-bottom: 10px !important;
    }
    button[data-baseweb="tab"]:hover {
        color: #1E293B !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #2563EB !important;
        font-weight: 600 !important;
    }
    [data-baseweb="tab-highlight"] {
        background-color: #2563EB !important;
        height: 2px !important;
    }

    /* Metrics, expanders, and circuit-breaker banners */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 14px 16px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: #475569 !important;
        font-size: 0.85rem;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #0F172A !important;
        font-weight: 700;
    }
    [data-testid="stExpander"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
    }
    .hop-box-ok {
        border: 1px solid #A7F3D0;
        border-left: 4px solid #059669;
        background-color: #ECFDF5;
        color: #065F46;
        padding: 10px 14px;
        border-radius: 8px;
        font-size: 0.98rem;
        font-weight: 600;
        margin-bottom: 10px;
    }
    .hop-box-halted {
        border: 1px solid #FECACA;
        border-left: 4px solid #DC2626;
        background-color: #FEF2F2;
        color: #991B1B;
        padding: 12px 14px;
        border-radius: 8px;
        font-size: 0.98rem;
        font-weight: 700;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Cached File Loaders ──────────────────────────────────────────────────────


def _mtime_ns(rel_path: str) -> int:
    p = resolve_repo_path(rel_path)
    return p.stat().st_mtime_ns if p.is_file() else 0


@st.cache_data(show_spinner=False)  # type: ignore[untyped-decorator]
def _cached_decision_rules(_mtime: int) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return load_decision_rules(), None
    except Exception as exc:
        return None, f"Could not load decision rules config: {exc}"


@st.cache_data(show_spinner=False)  # type: ignore[untyped-decorator]
def _cached_example_tasks(_mtime: int) -> tuple[dict[str, dict[str, Any]] | None, str | None]:
    try:
        return get_example_tasks(), None
    except Exception as exc:
        return None, f"Could not load example tasks config: {exc}"


@st.cache_data(show_spinner=False)  # type: ignore[untyped-decorator]
def _cached_registry_agents(
    _models_mtime: int,
    _bench_mtime: int,
) -> tuple[list[dict[str, Any]], str | None]:
    try:
        return get_registry_agents(), None
    except Exception as exc:
        return [], f"Could not load agent registry: {exc}"


@st.cache_data(show_spinner=False)  # type: ignore[untyped-decorator]
def _cached_task_division_max_hops(_bench_mtime: int) -> int:
    try:
        return get_task_division_max_hops()
    except Exception:
        return 10


@st.cache_data(show_spinner=False)  # type: ignore[untyped-decorator]
def _cached_benchmark_report(
    file_path: str,
    _file_mtime: int,
    pointer_path: str | None,
) -> dict[str, Any]:
    bundle, err = load_benchmark_bundle_safe(file_path)
    if err or bundle is None:
        return {"ok": False, "error": err or "Unable to parse benchmark results."}
    try:
        meta = get_benchmark_metadata(bundle, file_path, pointer_path)
        verdict = get_benchmark_verdict(bundle)
        return {
            "ok": True,
            "bundle": bundle,
            "meta": meta,
            "verdict": verdict,
        }
    except Exception as exc:
        return {"ok": False, "error": f"Failed to build benchmark report: {exc}"}


def _run_coro_sync(coro_fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Execute an async coroutine safely inside a single worker thread."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(lambda: asyncio.run(coro_fn(*args, **kwargs)))
        return future.result()


def _render_plan_table(plan_rows: list[dict[str, Any]]) -> None:
    if not plan_rows:
        st.info("No subtasks generated.")
        return
    st.dataframe(
        plan_rows,
        use_container_width=True,
        hide_index=True,
        column_config={
            "AI Difficulty": st.column_config.ProgressColumn(
                "AI Difficulty",
                min_value=0,
                max_value=5,
                format="%d / 5",
            ),
            "Adjusted Difficulty": st.column_config.ProgressColumn(
                "Adjusted Difficulty",
                min_value=0,
                max_value=5,
                format="%d / 5",
            ),
        },
    )


def _render_assignment_table(assignment_rows: list[dict[str, Any]]) -> None:
    if not assignment_rows:
        st.info("No agent assignments produced.")
        return
    st.dataframe(assignment_rows, use_container_width=True, hide_index=True)


def _render_task_results(res: dict[str, Any]) -> None:
    """Render full results of a completed or halted task-division run."""
    if not res.get("ok"):
        st.error(res.get("error", "Task execution failed."))
        return

    if res.get("error"):
        st.error(f"Run halted with message: {res['error']}")

    st.subheader("Plan")
    if res.get("plan_summary"):
        st.markdown(f"**Summary:** {res['plan_summary']}")
    _render_plan_table(res.get("plan_rows", []))

    st.subheader("Assignments")
    _render_assignment_table(res.get("assignment_rows", []))

    st.subheader("Message Timeline & Circuit Breaker")
    breaker = res.get("breaker_status") or {}
    hops = breaker.get("current_hop", 0)
    max_hops = breaker.get("max_hops", 5)
    if breaker.get("tripped"):
        reason = breaker.get("halt_reason") or "Hop limit reached"
        st.markdown(
            f'<div class="hop-box-halted">'
            f"Hops: {hops} / {max_hops} — CIRCUIT BREAKER HALTED SESSION: {reason}"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="hop-box-ok">'
            f"Hops: {hops} / {max_hops} (Circuit breaker OK)"
            f"</div>",
            unsafe_allow_html=True,
        )

    timeline_rows = res.get("timeline_rows", [])
    if timeline_rows:
        st.dataframe(timeline_rows, use_container_width=True, hide_index=True)
    else:
        st.info("No protocol messages recorded.")

    st.subheader("Merged Result")
    st.markdown(res.get("merged_output", ""))

    st.subheader("Run Metrics")
    cards = res.get("metric_cards") or {}
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Time (s)", f"{cards.get('total_time_s', 0.0):.3f}")
    c2.metric("Total Tokens", f"{cards.get('total_tokens', 0):,}")
    c3.metric("LLM Calls", str(cards.get("llm_calls", 0)))
    c4.metric("Repairs", str(cards.get("repairs", 0)))
    c5.metric(
        "Hops",
        f"{cards.get('hops', 0)} / {cards.get('max_hops', 5)}",
        delta="HALTED" if cards.get("halted") else None,
        delta_color="inverse" if cards.get("halted") else "off",
    )

    st.markdown("**Per-Agent Breakdown**")
    per_agent = res.get("per_agent_rows", [])
    if per_agent:
        st.dataframe(per_agent, use_container_width=True, hide_index=True)


# ── Load Shared Config ───────────────────────────────────────────────────────

rules_data, rules_err = _cached_decision_rules(_mtime_ns("config/decision_rules.yaml"))
examples_data, examples_err = _cached_example_tasks(_mtime_ns("config/benchmark.yaml"))
registry_agents, registry_err = _cached_registry_agents(
    _mtime_ns("config/models.yaml"),
    _mtime_ns("config/benchmark.yaml"),
)
task_division_max_hops = _cached_task_division_max_hops(_mtime_ns("config/benchmark.yaml"))
live_status = get_live_mode_status(reload_env=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.title("UACP-SCL Controls")

mode_options = ["Replay recorded run", "Live"]
if live_status["live_available"]:
    selected_mode_label = st.sidebar.radio(
        "Execution mode",
        mode_options,
        index=0,
    )
else:
    selected_mode_label = st.sidebar.radio(
        "Execution mode",
        mode_options,
        index=0,
        disabled=True,
    )
    st.sidebar.warning(live_status["message"])

active_mode = (
    "live"
    if (selected_mode_label == "Live" and live_status["live_available"])
    else "replay"
)
if active_mode == "replay":
    st.sidebar.caption("Replay mode active: zero network calls.")

st.sidebar.markdown("---")
st.sidebar.subheader("Registered Agents")
if registry_err:
    st.sidebar.error(registry_err)
elif registry_agents:
    for ag in registry_agents:
        st.sidebar.markdown(render_agent_card_html(ag), unsafe_allow_html=True)
else:
    st.sidebar.info("No agents registered.")

st.sidebar.markdown("---")
with st.sidebar.expander("Decision rules", expanded=False):
    if rules_err or rules_data is None:
        st.error(rules_err or "Decision rules config unavailable.")
    else:
        st.markdown("**Difficulty Rubric (1 to 5)**")
        rubric_rows = build_rubric_table_rows(rules_data)
        for row in rubric_rows:
            st.markdown(
                f"- **{row['Level']} ({row['Category']}):** {row['Criteria']}"
            )

        st.markdown("**Rule Adjustments**")
        for adj in rules_data.get("adjustments", []):
            st.markdown(f"- **{adj.get('label', adj.get('name'))}:** {adj.get('description')}")

        assign_rule = rules_data.get("assignment_rule") or {}
        st.markdown("**Assignment Rule**")
        st.markdown(str(assign_rule.get("summary", "")))

        limits = rules_data.get("limits") or {}
        st.markdown("**Negotiation & Hop Limits**")
        st.markdown(
            f"- Max negotiation rounds: `{limits.get('max_negotiation_rounds', 'N/A')}`  \n"
            f"- Circuit-breaker max hops: `{task_division_max_hops}`  \n"
            f"- Max agent load before counter: `{limits.get('max_agent_load', 'N/A')}`"
        )


# ── Main Single Page with Three Tabs ─────────────────────────────────────────

st.title("UACP-SCL — Multi-Agent Task Division & Benchmark")

tab_run, tab_bench, tab_how = st.tabs(
    ["Run a task", "Multi-agent vs single-agent", "How it works"]
)


# ── Tab 1: Run a task ────────────────────────────────────────────────────────

with tab_run:
    if examples_err or not examples_data:
        st.error(examples_err or "Example tasks could not be loaded.")
        selected_example_key = "custom"
        dataset_size = "small"
        task_text_value = st.text_area("Task", value="", height=110)
    else:
        ex_keys = list(examples_data.keys())
        ex_labels = {k: examples_data[k]["label"] for k in ex_keys}
        col_sel, col_size = st.columns([2, 1])

        with col_sel:
            selected_example_key = st.selectbox(
                "Example task",
                options=ex_keys,
                format_func=lambda k: ex_labels[k],
                key="selected_example_key",
            )

        selected_example = examples_data[selected_example_key]
        with col_size:
            if selected_example["has_ledger"]:
                size_opts = selected_example["size_options"]
                dataset_size = st.selectbox(
                    "Dataset size",
                    options=size_opts,
                    format_func=lambda s: (
                        f"{s} - {selected_example['size_descriptions'].get(s, '')}"
                    ),
                    key="selected_dataset_size",
                )
            else:
                dataset_size = "small"
                st.caption("Text task (no dataset size selector needed).")

        # Sync text area when user switches example preset
        if st.session_state.get("_last_example_key") != selected_example_key:
            st.session_state["task_input_box"] = selected_example["description"]
            st.session_state["_last_example_key"] = selected_example_key

        task_text_value = st.text_area(
            "Task",
            key="task_input_box",
            height=110,
        )

    run_clicked = st.button("Run", type="primary", key="run_task_btn")

    if run_clicked:
        if not task_text_value.strip():
            st.warning("Enter a task description before running.")
        else:
            stage_queue: queue.Queue[tuple[str, str, Any]] = queue.Queue()
            stages_order = ["Plan", "Assign", "Execute", "Merge"]
            stage_states: dict[str, str] = {st_name: "pending" for st_name in stages_order}
            stage_details: dict[str, str] = {
                st_name: build_stage_detail_text(st_name, "pending")
                for st_name in stages_order
            }
            status_slots: dict[str, Any] = {}
            detail_slots: dict[str, Any] = {}

            for st_name in stages_order:
                status_slots[st_name] = st.empty()
                status_slots[st_name].markdown(
                    render_stage_status_html(
                        st_name, stage_states[st_name], stage_details[st_name]
                    ),
                    unsafe_allow_html=True,
                )
                detail_slots[st_name] = st.empty()

            def _on_stage(stage: str, state: str, payload: Any) -> None:
                stage_queue.put((stage, state, payload))

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    lambda: asyncio.run(
                        run_task_pipeline_stages(
                            task_description=task_text_value.strip(),
                            mode=active_mode,
                            task_key=selected_example_key,
                            dataset_size=dataset_size,
                            max_hops=task_division_max_hops,
                            on_stage=_on_stage,
                        )
                    )
                )

                while not future.done() or not stage_queue.empty():
                    try:
                        stage_name, stage_state, payload = stage_queue.get(timeout=0.05)
                    except queue.Empty:
                        continue

                    slot = status_slots.get(stage_name)
                    if slot is None:
                        continue

                    detail_text = build_stage_detail_text(stage_name, stage_state, payload)
                    stage_states[stage_name] = stage_state
                    stage_details[stage_name] = detail_text
                    slot.markdown(
                        render_stage_status_html(stage_name, stage_state, detail_text),
                        unsafe_allow_html=True,
                    )

                    if stage_state == "complete":
                        detail_slot = detail_slots[stage_name]
                        with detail_slot.expander(
                            f"{stage_name} output",
                            expanded=False,
                        ):
                            if stage_name == "Plan" and isinstance(payload, list):
                                _render_plan_table(payload)
                            elif stage_name == "Assign" and isinstance(payload, list):
                                _render_assignment_table(payload)
                            elif stage_name == "Execute" and isinstance(payload, list):
                                for item in payload:
                                    st.write(
                                        f"- **{item.subtask_id}** ({item.executor}): "
                                        f"{item.status} ({item.execution_time_s:.3f}s)"
                                    )
                            elif stage_name == "Merge" and isinstance(payload, dict):
                                st.write("Merged output and final metrics ready below.")

                try:
                    run_result = future.result()
                except Exception as exc:
                    run_result = {"ok": False, "error": f"Run failed: {exc}"}

            if not run_result.get("ok"):
                err_msg = str(run_result.get("error") or "Execution failed")
                failed_stage = next(
                    (s for s in stages_order if stage_states[s] == "running"),
                    next((s for s in stages_order if stage_states[s] == "pending"), "Execute"),
                )
                stage_states[failed_stage] = "failed"
                stage_details[failed_stage] = err_msg
                status_slots[failed_stage].markdown(
                    render_stage_status_html(failed_stage, "failed", err_msg),
                    unsafe_allow_html=True,
                )
            elif run_result.get("error"):
                halt_msg = str(run_result["error"])
                stage_states["Execute"] = "halted"
                stage_details["Execute"] = halt_msg
                status_slots["Execute"].markdown(
                    render_stage_status_html("Execute", "halted", halt_msg),
                    unsafe_allow_html=True,
                )

            st.session_state["last_stage_status"] = [
                {
                    "stage": s,
                    "state": stage_states[s],
                    "detail": stage_details[s],
                }
                for s in stages_order
            ]
            st.session_state["last_task_run"] = run_result

    elif "last_stage_status" in st.session_state:
        for row in st.session_state["last_stage_status"]:
            st.markdown(
                render_stage_status_html(row["stage"], row["state"], row["detail"]),
                unsafe_allow_html=True,
            )

    if "last_task_run" in st.session_state:
        st.markdown("---")
        _render_task_results(st.session_state["last_task_run"])


# ── Tab 2: Multi-agent vs single-agent ───────────────────────────────────────

with tab_bench:
    resolved = resolve_benchmark_results_path("results")
    if not resolved["found"] or resolved["path"] is None:
        st.warning(resolved.get("error") or "Benchmark results file not found.")
    else:
        src_path = Path(resolved["path"])
        ptr_path = resolved["pointer_path"]
        bench_data = _cached_benchmark_report(
            str(src_path),
            src_path.stat().st_mtime_ns,
            str(ptr_path) if ptr_path else None,
        )
        if not bench_data.get("ok"):
            st.error(bench_data.get("error", "Unable to display benchmark data."))
        else:
            bundle = bench_data["bundle"]
            meta = bench_data["meta"]
            verdict = bench_data["verdict"]

            if meta["is_dry_run"]:
                st.warning(
                    f"DRY RUN WARNING ({meta['banner']}): These metrics were generated "
                    "offline with FakeAdapter to verify the pipeline. They do not represent "
                    "live LLM model performance."
                )

            st.markdown("**Data Source & Models**")
            ptr_note = f" (via pointer `{meta['pointer_file']}`)" if meta["pointer_file"] else ""
            st.markdown(
                f"- **File:** `{meta['source_file']}`{ptr_note}\n"
                f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`\n"
                f"- **Repeats per size:** `{meta['repeats']}`\n"
                + "\n".join(f"- {m}" for m in meta["models_lines"])
            )

            size_choices = [*meta["sizes"], "All sizes"] if meta["sizes"] else ["All sizes"]
            selected_bench_size = str(
                st.selectbox(
                    "Dataset size",
                    options=size_choices,
                    index=0,
                    key="benchmark_size_selector",
                )
                or size_choices[0]
            )

            st.subheader(f"Side-by-Side Comparison ({selected_bench_size})")
            comp_rows = build_benchmark_comparison_rows(bundle, selected_bench_size)
            st.dataframe(comp_rows, use_container_width=True, hide_index=True)
            st.caption(
                "Time, token, cost, offload, and LLM call metrics average completed runs "
                "(`schema_ok == True`) only; Schema Pass Rate, Detection F1, and Fix Rate "
                "cover all attempted runs."
            )

            st.subheader("Charts")
            charts = build_benchmark_chart_data(bundle, selected_bench_size)
            ch_col1, ch_col2 = st.columns(2)
            with ch_col1:
                st.markdown("**Active Time (s)**")
                st.bar_chart(charts["active_time_s"], x="System", y="Active Execution Time (s)")
                st.markdown("**Strong-Model Tokens**")
                st.bar_chart(
                    charts["strong_model_tokens"], x="System", y="Strong-Model Tokens Consumed"
                )
            with ch_col2:
                st.markdown("**Total Tokens**")
                st.bar_chart(charts["total_tokens"], x="System", y="Total Tokens Consumed")
                st.markdown("**Anomaly Detection F1**")
                st.bar_chart(charts["f1"], x="System", y="Anomaly Detection F1 Score")

            if "estimated_cost_usd" in charts:
                st.markdown("**Equivalent Compute Cost (USD / 1k runs)**")
                st.bar_chart(
                    charts["estimated_cost_usd"],
                    x="System",
                    y="Equivalent Compute Cost (USD / 1k runs)",
                )
                st.caption(
                    "Reference pay-as-you-go equivalent cost from config/benchmark.yaml "
                    "(all live benchmark runs use free-tier APIs)."
                )

            st.subheader("Computed Verdict (from uacp.benchmark.report)")
            st.markdown(verdict["markdown"])

    st.markdown("---")
    st.subheader("Live Single-Run Comparison on Tab 1 Task")
    current_task_text = st.session_state.get("task_input_box", "").strip()
    current_ex_key = st.session_state.get("selected_example_key", "ledger_audit")
    current_size = st.session_state.get("selected_dataset_size", "small")

    if not live_status["live_available"]:
        st.button(
            "Run one live comparison on the task from the first tab",
            disabled=True,
            key="live_compare_disabled_btn",
        )
        st.caption(live_status["message"])
    else:
        if st.button(
            "Run one live comparison on the task from the first tab",
            key="live_compare_btn",
        ):
            if not current_task_text:
                st.warning("Enter a task in the first tab before running a live comparison.")
            else:
                try:
                    est = estimate_live_comparison_calls(
                        task_key=current_ex_key,
                        dataset_size=current_size,
                        task_description=current_task_text,
                    )
                    st.session_state["pending_live_compare"] = est
                except Exception as exc:
                    st.error(f"Could not estimate calls: {exc}")

        if "pending_live_compare" in st.session_state:
            est = st.session_state["pending_live_compare"]
            st.info(
                f"Confirmation required before calling live APIs:\n\n"
                f"- **Maximum worst-case LLM calls:** `{est['max_calls']}` "
                f"(expected ~`{est['expected_calls']}`)\n"
                f"- **Single-Agent model alias:** `{est['single_alias']}`\n"
                f"- **Multi-Agent aliases:** planner "
                f"`{est.get('planner_alias', est['beta_alias'])}`, "
                f"`{est['alpha_alias']}` + `{est['beta_alias']}`"
            )
            conf_c1, conf_c2 = st.columns(2)
            with conf_c1:
                if st.button("Confirm & Run Live Comparison", type="primary", key="confirm_live"):
                    with st.spinner("Running single-agent and multi-agent live comparison..."):
                        comp_res = _run_coro_sync(
                            run_single_live_comparison,
                            task_description=current_task_text,
                            task_key=current_ex_key,
                            dataset_size=current_size,
                        )
                    st.session_state["live_compare_result"] = comp_res
                    st.session_state.pop("pending_live_compare", None)
                    st.rerun()
            with conf_c2:
                if st.button("Cancel", key="cancel_live"):
                    st.session_state.pop("pending_live_compare", None)
                    st.rerun()

        if "live_compare_result" in st.session_state:
            lcr = st.session_state["live_compare_result"]
            if lcr.get("ok"):
                st.dataframe(lcr["rows"], use_container_width=True, hide_index=True)
            else:
                st.error(lcr.get("error", "Live comparison failed."))


# ── Tab 3: How it works ──────────────────────────────────────────────────────

with tab_how:
    st.subheader("How UACP-SCL Divides & Coordinates Work")
    st.markdown(
        "UACP-SCL separates prompt specification (**SCL**) from multi-agent messaging "
        "(**UACP**). Instead of sending every task to one monolithic model, a planner "
        "splits work into subtasks, adjusts difficulty with deterministic rules, queries "
        "the capability directory, negotiates assignments over JSON-RPC 2.0, executes tasks "
        "across agents with a shared Whiteboard, and merges the verified outputs."
    )

    st.subheader("Pipeline Flow")
    st.markdown(
        "\n".join(
            [
                "1. **Task:** User submits a goal (payment-event data audit & auto-patch, "
                "bug diagnosis + Python fix/tests, or simple utility).",
                "2. **Planner:** `TaskDivisionCoordinator` compiles `examples/task_planner.scl` "
                "into an acyclic DAG of subtasks.",
                "3. **Difficulty Scores:** AI scores map to 1-5 and adjust for input size, "
                "code needs, and dependencies.",
                "4. **Directory:** `CapabilityRegistry` lists active agents with "
                "`complexity_level`, strengths, current load, and cost.",
                "5. **Negotiation:** `DefaultNegotiationPolicy` evaluates `uacp.negotiate` "
                "proposals (within round limits) and logs why each candidate won or lost.",
                "6. **Agents:** Selected agents run subtasks (`Alpha` for deep analysis, "
                "`Beta` for sandboxed code or fast tasks).",
                "7. **Whiteboard:** Artifacts (`findings.v1`, `subtask_result.*`, "
                "`final_report.v1`) and hops live on the SHA-256 Whiteboard under the breaker.",
                "8. **Merge:** Results merge in dependency order alongside token, repair, "
                "latency, and hop metrics.",
            ]
        )
    )

    st.subheader("Difficulty Rubric (1 to 5)")
    if rules_err or rules_data is None:
        st.error(rules_err or "Difficulty rubric could not be loaded from config.")
    else:
        st.dataframe(
            build_rubric_table_rows(rules_data),
            use_container_width=True,
            hide_index=True,
        )
