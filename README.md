# UACP-SCL

UACP-SCL combines the **Semantic Context Layer (SCL)**, an XML-like prompt and schema language compiled into provider-native requests without changing agent code, with the **Unified Agent Communication Protocol (UACP)**, a JSON-RPC 2.0 coordination layer featuring capability discovery, difficulty-aware assignment, a hash-chained Whiteboard, and a 5-hop circuit breaker. It lets multiple LLM agents split complex tasks across strong and fast free-tier models while preventing infinite delegation loops. A built-in benchmark suite and Streamlit app let you inspect every task-division decision and compare multi-agent execution against a single-agent baseline both offline and live.

---

## Offline Quickstart (Zero API Keys or Internet Required)

### 1. Install

```powershell
python -m venv .venv
.venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -e ".[dev,gemini,openai-compat,ui]"
```

### 2. Run the Offline Demos

```powershell
# Validate an SCL contract and inspect AST
scl lint examples/financial_auditor.scl
scl ast examples/financial_auditor.scl

# Prepare a 5-row sample payload and compile for two providers offline (no keys printed)
python -c "import json, pathlib; ledger = json.loads(pathlib.Path('examples/data/ledger_with_anomalies.json').read_text(encoding='utf-8')); pathlib.Path('ledger_input.json').write_text(json.dumps({'runtime': {'payload': {'ledger_v1': ledger[:5]}}}), encoding='utf-8')"
scl compile examples/financial_auditor.scl --alias alpha_default --data ledger_input.json
scl compile examples/financial_auditor.scl --alias beta_default --data ledger_input.json

# Run complexity-based task division offline
uacp run divide-task --offline

# Run the forensic audit + sandbox remediation challenge offline
uacp run validation-challenge --offline

# Trigger the 5-hop circuit breaker demo
uacp run loop-demo --max-hops 5

# Run the single-agent vs multi-agent benchmark dry run (FakeAdapter only)
uacp benchmark run --dry-run
```

### 3. Open the Streamlit App

```powershell
streamlit run frontend/app.py
```

In the sidebar, select **Replay recorded run** to run the ledger audit-and-fix, mixed-difficulty text, and simple tasks completely offline, and inspect benchmark charts and computed verdicts in the **Multi-agent vs single-agent** tab.

---

## Adding Free API Keys

UACP-SCL uses **free-tier APIs only** by default (`config/models.yaml`) and never requires a paid subscription.

1. Copy the template environment file:
   ```powershell
   copy .env.example .env
   # Linux/macOS: cp .env.example .env
   ```
2. Add your free keys to `.env` (`.env` is listed in `.gitignore` and is never displayed or logged):
   ```ini
   GEMINI_API_KEY="AIzaSy..."
   GROQ_API_KEY="gsk_..."
   # Optional:
   OPENROUTER_API_KEY=""
   OLLAMA_HOST="http://localhost:11434"
   ```
3. Model IDs and rate limits live exclusively in [`config/models.yaml`](config/models.yaml) (`alpha_default` defaults to Google Gemini `gemini-3.1-flash-lite`, `beta_default` to Groq `openai/gpt-oss-20b`, while `alpha_gemini`, `alpha_gpt_oss`, and `alpha_qwen` preserve optional `gemini-3.8-flash`, `openai/gpt-oss-120b`, and `qwen/qwen3.8-27b` aliases). Once required keys are present in `.env`, **Live** mode becomes enabled in the Streamlit sidebar and CLI runners (`--yes`).

---

## Project Structure

```text
uacp-scl/
├── config/
│   ├── benchmark.yaml              # Benchmark dataset presets (small, medium, large) & aliases
│   ├── decision_rules.yaml         # 1-5 difficulty rubric, adjustments, assignment & hop limits
│   └── models.yaml                 # Provider endpoints, model aliases, and free-tier quotas
├── docs/
│   ├── ARCHITECTURE.md             # Subsystem architecture, hash chain, and sandbox model
│   ├── BENCHMARK.md                # Benchmark methodology, caveats, and output artifacts
│   ├── DECISIONS.md                # Architectural Design Decisions (D-1 through D-34)
│   ├── DEMO_SCRIPT.md              # Step-by-step numbered evaluator walkthrough
│   ├── FINAL_CHECKLIST.md          # Pre-demo security, offline, and test verification list
│   ├── SCL_SPEC.md                 # SCL language specification
│   └── UACP_SPEC.md                # UACP JSON-RPC 2.0 protocol specification
├── examples/
│   ├── data/                       # Deterministic double-entry ledger generator & fixtures
│   ├── recorded/                   # Offline recorded replay fixtures (zero API keys)
│   ├── beta_mitigator.scl          # Remediation code generation SCL contract
│   ├── financial_auditor.scl       # Forensic financial audit SCL contract
│   ├── single_agent.scl            # Monolithic baseline SCL contract
│   ├── task_planner.scl            # Task decomposition & scoring SCL contract
│   └── task_worker.scl             # Subtask worker execution SCL contract
├── frontend/
│   ├── app.py                      # Single-page, 3-tab Streamlit UI
│   └── helpers.py                  # Pure, unit-testable rules, pipeline, & benchmark logic
├── results/                        # Saved benchmark JSON bundles, latest pointer, & charts
├── scripts/                        # Evaluation, benchmark, and provider smoke-test scripts
├── src/uacp/
│   ├── adapters/                   # Provider SDK isolation (Gemini, Groq/OpenAI-compat, Ollama, Fake)
│   ├── agents/                     # Alpha, Beta, TaskDivisionCoordinator, and subprocess sandbox
│   ├── benchmark/                  # Single vs multi-agent runner, metrics, and report generator
│   ├── memory/                     # SHA-256 hash-chained Whiteboard & SQLite knowledge store
│   ├── observability/              # OpenTelemetry-aligned spans, secret-scrubbed logs, QuotaGuard
│   ├── protocol/                   # JSON-RPC 2.0 messages, Router, CircuitBreaker, Negotiation
│   ├── runner/                     # Pipeline runners, tracing wrappers, and record/replay
│   ├── scl/                        # SCL lexer, parser, AST, variable binder, & validator
│   ├── server/                     # Optional FastAPI HTTP/WebSocket UACP server
│   └── cli.py                      # Typer CLI entry points (`scl` and `uacp`)
├── tests/                          # Unit, integration, property-based, and e2e test suites
├── .env.example                    # Free-tier environment variable template
├── AGENTS.md                       # Master architectural rules and workflow
└── pyproject.toml                  # Dependencies, scripts, ruff, mypy, and pytest config
```

---

## Verification Commands

```powershell
pytest -m "not live"
ruff check src/ frontend/ tests/
mypy src/uacp/ frontend/
```
