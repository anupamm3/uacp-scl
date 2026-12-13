# UACP-SCL Benchmark Guide

This benchmark measures **single-agent monolithic execution** against **multi-agent task division** (`TaskDivisionCoordinator` -> negotiation -> `AlphaResearchAgent` -> `BetaExecutionAgent` -> merge) on the same synthetic double-entry financial audit and remediation task (`config/benchmark.yaml`).

---

## 1. Prerequisites & Configuration

- Free API keys live in `.env` (git-ignored, never committed or printed):
  - `GEMINI_API_KEY` for `alpha_default` (`gemini-3.1-flash-lite`) and optional `alpha_gemini` (`gemini-3.8-flash`) (see `config/models.yaml`)
  - `GROQ_API_KEY` for `beta_default` (`openai/gpt-oss-20b`) and optional `alpha_gpt_oss` (`openai/gpt-oss-120b`) / `alpha_qwen` (`qwen/qwen3.8-27b`)
- Dataset presets (`small`, `medium`, `large`), default repeats (`3`), and chunk limits live in `config/benchmark.yaml`.
- Model aliases and rate limits live in `config/models.yaml`:
  - Single-agent baseline uses `--single-alias`, defaulting to the alias of the agent with the highest `complexity_level` in the task-division `CapabilityRegistry` (`alpha_default`, complexity level 5).
  - Multi-agent routes `task_planning` (`planner_alias: beta_default` in `config/benchmark.yaml`) and remediation code synthesis/sandboxing to `beta_default` (complexity level 3), reserving `alpha_default` (complexity level 5) exclusively for high-complexity forensic auditing (`financial_audit`). This cuts strong-model calls per multi-agent run by 1 while preserving negotiation and complexity-based routing.
- Note: The optional concurrent ("multi-agent parallel") variant is skipped here because the forensic audit -> remediation pipeline is sequential (`subtask-2` depends on `subtask-1`), `Agent.scl_path` is mutated per call on shared agent instances, and free-tier `QuotaGuard` limits serialize concurrent calls.

---

## 2. Exact Commands

### Dry Run (Offline Pipeline Verification Only)

Uses `FakeAdapter` with zero network calls. Every console banner, JSON file, Markdown heading, CSV row, and chart is labelled `DRY RUN - NOT REAL RESULTS` and saved exclusively under `results/DRYRUN_*`:

```powershell
uacp benchmark run --dry-run
# or via thin wrapper:
python scripts/run_benchmark.py run --dry-run
```

### Live Benchmark Run

Before making any live API calls, the runner prints the expected and worst-case maximum LLM call count across selected sizes and repeats, and asks for interactive confirmation (or `--yes`):

```powershell
# Default presets (small, medium, large) with 3 repeats
uacp benchmark run --yes

# Custom subset of sizes, repeats, single-agent alias, and hard call cap
uacp benchmark run --sizes small medium --repeats 3 --single-alias alpha_default --max-calls 40 --yes

# Equivalent wrapper invocation
python scripts/run_benchmark.py run --sizes small medium large --repeats 3 --yes --max-calls 60
```

### Offline Report Regeneration

Regenerates `results/benchmark_summary.md`, `results/benchmark_summary.csv`, and PNG charts in `results/charts/` from any saved results file:

```powershell
uacp benchmark report --input results/benchmark_results.json
# or:
python scripts/run_benchmark.py report --input results/benchmark_results.json
```

(Optional `matplotlib` is required for PNG charts; Markdown and CSV generation work without it.)

---

## 3. Output Artifacts & How to Read Results

- `results/benchmark_results_<timestamp>.json`: Immutable timestamped archive of every run, per-call usage, config, model aliases/IDs (zero API keys).
- `results/latest.json`: Pointer to the newest timestamped archive.
- `results/benchmark_results.json`: Canonical latest bundle (never overwritten without archiving unarchived previous data).
- `results/benchmark_summary.md`: Per-size comparison tables showing `mean (min to max)` across repeats, plus a dynamically computed **Verdict** section (including where multi-agent performs worse).
- `results/benchmark_summary.csv`: Flat tabular summary for spreadsheet or script inspection (includes `completed_runs` and `aggregation_scope`).
- `results/charts/*.png`: Grouped bar charts (with min-to-max error bars) for `active_time_s`, `total_tokens`, `strong_model_tokens`, `estimated_cost_usd` (USD per 1,000 runs), `f1`, and `fix_rate`.

### Completed-Run Aggregation Rule

- **Completed Runs Only (`schema_ok == True`):** Time (`active_time_s`, `wall_time_s`, `waited_s`), token (`input_tokens`, `output_tokens`, `total_tokens`, `strong_model_tokens`), `estimated_cost_usd`, `fast_model_offload_pct`, LLM call/repair counts, and Verdict token/cost/latency deltas average **completed runs only**. Failed `0`-token runs (e.g., HTTP 429 rate limits or 503 outages) never deflate token/cost means. If `0` runs complete for a `(size, system)`, tables display `N/A (0/N completed)`.
- **All Attempted Runs:** `Schema Valid Rate`, `Detection F1`, `Fix Rate`, and `Failures / Errors` aggregate across **all attempted runs** (with completed-run `F1` and `Fix Rate` also shown when a size has incomplete runs).

### Key Metrics

- `wall_time_s`: Total elapsed seconds for the run.
- `waited_s`: Seconds spent sleeping in `QuotaGuard` throttling or rate-limit backoff.
- `active_time_s = max(0, wall_time_s - waited_s)`: Active execution time excluding free-tier rate-limit sleeps so throttling does not distort latency comparisons.
- `input_tokens`, `output_tokens`, `total_tokens`, `llm_calls`, `repairs`: Total LLM usage and repair attempts (schema validation repairs + sandbox code repairs).
- `strong_model_tokens`, `strong_model_calls`: Usage specifically on the highest-`complexity_level` alias (`alpha_default` by default).
- `estimated_cost_usd`: Equivalent pay-as-you-go USD cost computed from `per_model_tokens` (`input_tokens` and `output_tokens`) using `reference_pricing_per_1m_usd` in `config/benchmark.yaml` (`N/A` if a model ID is unlisted or dry-run). Reported in tables and charts as **USD / 1k runs**.
- `fast_model_offload_pct`: Percentage of `total_tokens` handled by models other than `strong_model_alias` (`0.0%` for single-agent).
- `schema_ok`: Whether final structured output satisfied strict schema checks (`FinalReport` and, for single-agent, `examples/single_agent.scl`).
- `precision`, `recall`, `f1`: Anomaly detection accuracy against `ground_truth.json`.
- `fix_rate`: Fraction of baseline anomalies (`find_anomalies_baseline`) eliminated after running the generated `mitigate()` function inside `run_in_sandbox`.
- `hops`, `subtask_count`: UACP protocol hops and planned DAG subtasks (multi-agent only).
- `error_reason`: Failure cause when a run fails (e.g., `context_limit`, `max_calls_exceeded`, `rate_limited`, `schema_violation`, or `sandbox_failed`).

---

## 4. What Is and Is Not Fair in This Comparison

### What Is Fair
- **Identical inputs per `(size, repeat)`:** Both systems receive the exact same deterministically seeded `ledger` and `ground_truth` from `examples/data/make_ledger.py`.
- **Same verification & sandbox:** Both systems' remediation code is checked with `static_check`, executed in `run_in_sandbox`, and scored with `find_anomalies_baseline`.
- **Same repair limits:** Both systems allow up to 2 schema repairs inside `invoke_with_repair` and 1 code-execution repair pass after a sandbox failure.
- **No silent truncation:** If the single-agent full-ledger prompt exceeds `max_context`, the run fails explicitly with `context_limit` instead of dropping ledger rows.
- **Throttling separated from latency:** `active_time_s` removes `QuotaGuard` and backoff sleeps (`waited_s`) from timing.

### What Is Not Perfectly Equal (Caveats to Keep in Mind)
- **Model family & provider differences:** Single-agent runs entirely on `--single-alias` (default `alpha_default`, Google Gemini `gemini-3.1-flash-lite`), whereas multi-agent splits planning/auditing (`alpha_default` for complex reasoning, `beta_default` for planning/remediation on Groq `openai/gpt-oss-20b`). Latency, token counts, and coding reliability partly reflect differences across providers and model tiers (plus optional swaps to `alpha_gemini`, `alpha_gpt_oss`, or `alpha_qwen`) rather than architecture alone.
- **Free-tier rate limits:** Gemini (`15` RPM / `250,000` TPM / `500` RPD on `gemini-3.1-flash-lite`) and Groq (`6,000` TPM / `30` RPM on `openai/gpt-oss-20b`, or `8,000` TPM / `30` RPM / `1,000` RPD on optional `alpha_gpt_oss` / `alpha_qwen`) free-tier quotas impose throttling (`waited_s`) and occasional transient rate-limit failures (`RateLimited`), especially if prompts approach the per-minute token ceiling.
- **Reference pricing caveat:** All live benchmark runs use free-tier APIs (actual spend is `$0.00`). `reference_pricing_per_1m_usd` in `config/benchmark.yaml` provides illustrative pay-as-you-go rates solely to express equivalent compute cost (USD per 1,000 runs) across strong vs fast model mixes; unlisted/dry-run model IDs report `N/A`.
- **Small sample size & repeat variance:** The default `repeats: 3` keeps live runs inside free-tier daily quotas, which means a single outlier repair or provider hiccup shifts the mean noticeably. Always inspect the reported `min to max` ranges and failure counts alongside the mean.
- **Synthetic task structure:** `make_ledger.py` generates clean double-entry transactions with 4 deterministic anomaly classes; larger real-world datasets or other domains may show different chunking and coordination trade-offs.
