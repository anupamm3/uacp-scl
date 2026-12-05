# UACP-SCL

**Unified Agent Communication Protocol (UACP) & Semantic Context Layer (SCL)**

A vendor-neutral, deterministic, and loop-safe multi-agent coordination framework designed for collaborative LLM systems.

[![CI](.github/workflows/ci.yml)](.github/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)
[![Coverage 90%](https://img.shields.io/badge/coverage-90%25-brightgreen.svg)](docs/EVAL_RESULTS.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## The Problem: Why Multi-Agent Systems Break Down

Building production-grade multi-agent LLM systems presents four major operational challenges:

1. **Vendor Lock-in & Fragmented Prompts:** Prompts are tightly coupled to specific provider SDKs (OpenAI, Gemini, Anthropic), making cross-provider routing or migration painful and brittle.
2. **Unbounded Runaway Delegation Loops:** Without authoritative protocol-level circuit breakers, peer-to-peer agent delegation can ping-pong endlessly, rapidly exhausting API rate limits and token budgets.
3. **State Corruption & Split-Brain Drift:** Shared agent memory frequently lacks cryptographic verification, making multi-turn state transitions vulnerable to silent data corruption or concurrent overwrite races.
4. **Monolithic Task Execution:** Complex tasks given to single monolithic prompts suffer from high failure rates, schema hallucination, and excessive reasoning token spend on routine subtasks.

**UACP-SCL** solves these challenges by decoupling prompt specifications from model APIs, bounding communications with a strict 5-hop circuit breaker, cryptographically verifying shared state, and dynamically dividing tasks across cognitive tiers.

---

## Core Technologies: SCL & UACP

### 1. SCL (Semantic Context Layer)
A domain-specific XML markup language (`<scl>`) that defines an agent's persona (`<identity>`), runtime variables (`<variable>`), few-shot demonstrations (`<example>`), and strict output contracts (`<output>`). SCL compiles down into native LLM request payloads across supported providers without code changes:
- **XML-Injection Resilience:** Runtime variable binding automatically sanitizes tag markers (`<` $\rightarrow$ `&lt;`, `>` $\rightarrow$ `&gt;`), preventing prompt injection escapes.
- **Provider Parity:** Compiles to Gemini `system_instruction` with OpenAPI-compatible schemas, or Groq/OpenAI system messages with strict JSON schemas.
- **Automated Self-Repair:** Employs `invoke_with_repair` to catch schema violations and feed diagnostic errors back to the model for automated correction.

### 2. UACP (Unified Agent Communication Protocol)
A standardized, vendor-neutral messaging protocol built on **JSON-RPC 2.0**:
- **Authoritative Circuit Breaker:** Tracks message hops on the shared Whiteboard and halts any delegation chain at hop 5 (`HOP_LIMIT_EXCEEDED`, JSON-RPC error `-32001`).
- **Capability Discovery & Ranking:** Dynamically registers `AgentCard` manifests and matches subtasks by complexity, skills, and current server load.
- **Bilateral Constraint Negotiation:** Enables agents to dynamically negotiate task difficulty, deadlines, and token budgets (`uacp.negotiate`).
- **Cryptographic Session Handoff:** Verifies SHA-256 state chain integrity before ownership transfer and enforces read-only observer protection (`uacp.handoff`).

### 3. Complexity-Based Multi-Agent Task Planning & Division
Automatically decomposes complex goals into a directed acyclic graph (DAG) of subtasks, scores each subtask on a 1–10 complexity scale (`low`: 1–4, `medium`: 5–6, `high`: 7–10), and routes:
- **High Complexity ($\ge 7$):** Routed to deep-reasoning models (Agent Alpha / Gemini).
- **Low / Medium Complexity ($< 7$):** Routed to fast, lightweight models (Agent Beta / Groq / Ollama).
- **Artifact Passing:** Intermediate subtask outputs are persisted to the Whiteboard and synthesized into unified deliverables.

---

## High-Level Architecture

```mermaid
flowchart TD
    subgraph SCL_Layer["Semantic Context Layer (SCL)"]
        Spec[".scl Contract Specification"] --> Parser["Parser & Validator"]
        Parser --> Binder["Variable Binder (XML Escaping)"]
        Binder --> Normalizer["Schema Normalizer"]
    end

    subgraph Adapters["Provider Isolation Layer (src/uacp/adapters/)"]
        Normalizer --> AdapterBase["Adapter Base (QuotaGuard & Retries)"]
        AdapterBase --> Gemini["GeminiAdapter (Free Key)"]
        AdapterBase --> Groq["OpenAICompatAdapter (Groq Free)"]
        AdapterBase --> Ollama["OllamaAdapter (Local OSS)"]
    end

    subgraph UACP_Protocol["UACP Protocol (JSON-RPC 2.0)"]
        Router["UACP Router"]
        CB["Circuit Breaker (5-Hop Ceiling)"]
        Registry["Capability Registry"]
        Router <--> CB
        Router <--> Registry
    end

    subgraph Agents["Collaborating Agents"]
        Alpha["Agent Alpha (Auditor & Planner)"]
        Beta["Agent Beta (Execution & Sandbox)"]
        Alpha <--> Router
        Beta <--> Router
    end

    subgraph Memory_Layer["Shared Memory & Knowledge"]
        WB["Ephemeral Whiteboard (SHA-256 Hash Chain)"]
        KS["Persistent Knowledge Store (SQLite & Embeddings)"]
        CR["Contradiction Resolver (Recency / Certainty)"]
        KS <--> CR
        Agents <--> WB
    end
```

---

## Benchmark Highlights: Multi-Agent vs. Single-Agent

Evaluation benchmarks (5 iterations, deterministic offline fixtures) demonstrate the quantifiable benefits of complexity-based multi-agent coordination over monolithic prompts:

| Evaluation Dimension | Multi-Agent (UACP-SCL) | Single-Agent Baseline | Improvement |
| :--- | :---: | :---: | :---: |
| **Subtask Completion Rate** | **100.0%** | 75.0% | **+25.0%** |
| **Schema Pass Rate** | **100.0%** | 100.0% | Complete reliability |
| **Average Repairs** | **0.0** | 0.4 | 0 schema repairs needed |
| **Complexity Token Offload** | **33.3%** | 0.0% | **33.3% shifted to fast tier** |
| **Runaway Loop Safety** | **Enforced (Hop 5 Halt)** | None (Unbounded risk) | Guaranteed safety |
| **Cross-Provider Parity** | **4/4 Providers Verified** | Single vendor lock-in | Fake, Gemini, Groq, Ollama |
| **Cryptographic Integrity** | **100% Tamper Detection** | None | SHA-256 hash chain (`0.43 ms`) |

> [!TIP]
> Read the complete methodology, forensic validation challenge results (100% precision/recall/mitigation), and raw benchmark data in [docs/EVAL_RESULTS.md](docs/EVAL_RESULTS.md).

---

## Offline Quickstart (Zero API Keys or Internet Needed)

UACP-SCL is fully testable and runnable out-of-the-box without configuring any API keys or live network access:

```powershell
# 1. Clone repository and create a virtual environment
git clone https://github.com/your-org/uacp-scl.git
cd uacp-scl
python -m venv .venv
.venv\Scripts\activate
# On Linux/macOS: source .venv/bin/activate

# Install core, dev tools, provider adapters (for compilation), and Streamlit UI
pip install -e ".[dev,gemini,openai-compat,ui]"

# 2. Lint and compile an SCL contract offline
scl lint examples/financial_auditor.scl
python -c "import json, pathlib; ledger = json.loads(pathlib.Path('examples/data/ledger_with_anomalies.json').read_text(encoding='utf-8')); pathlib.Path('ledger_input.json').write_text(json.dumps({'runtime': {'payload': {'ledger_v1': ledger[:5]}}}), encoding='utf-8')"
scl compile examples/financial_auditor.scl --alias fake --data ledger_input.json
scl compile examples/financial_auditor.scl --alias alpha_default --data ledger_input.json

# 3. Run the Complexity-Based Task Planning & Division demo offline
uacp run divide-task --offline

# 4. Run the end-to-end Forensic Validation Challenge offline
uacp run validation-challenge --offline

# 5. Run the Circuit Breaker Runaway Loop Demo (trips at hop 5)
uacp run loop-demo --max-hops 5

# 6. Launch the interactive Streamlit UI
streamlit run frontend/app.py
```

---

## Live Free-Tier Setup

To execute against live LLM endpoints, configure `.env` using **free-tier** API keys. UACP-SCL never requires paid services:

1. Copy the sample environment file:
   ```bash
   cp .env.example .env
   ```
2. Populate your free keys in `.env`:
   ```ini
   # Google Gemini API (Free tier key from Google AI Studio)
   GEMINI_API_KEY="AIzaSy..."

   # Groq API (Free tier OpenAI-compatible key from console.groq.com)
   GROQ_API_KEY="gsk_..."

   # Optional: OpenRouter free models & Local Ollama (no API key needed)
   OPENROUTER_API_KEY=""
   OLLAMA_HOST="http://localhost:11434"
   ```
3. Run a live multi-agent workflow:
   ```powershell
   uacp run divide-task --task "Audit forensic transactions and generate remediation" --yes
   ```

---

## User Interface & Dashboard

The Streamlit UI provides real-time pipeline monitoring, interactive prompt compilation, distributed trace visualization, and architecture references:

```powershell
streamlit run frontend/app.py
```

Screenshot placeholders for visual documentation live under [`docs/images/`](docs/images/README.md):

| Page | Description | Planned Screenshot Path |
| :--- | :--- | :--- |
| **SCL Playground** | Live editor to parse, bind, and cross-compile SCL contracts. | `docs/images/playground.png` *(placeholder — capture via Streamlit)* |
| **Agent Pipeline** | Live multi-agent execution feed with Whiteboard event auditing. | `docs/images/pipeline.png` *(placeholder — capture via Streamlit)* |
| **Trace** | Hierarchical OpenTelemetry span tree and rate limit quota dials. | `docs/images/trace_tree.png` *(placeholder — capture via Streamlit)* |
| **About** | System architecture diagrams and UACP protocol specifications. | `docs/images/circuit_breaker.png` *(placeholder — capture via Streamlit)* |

---

## Repository Structure

```text
uacp-scl/
├── config/
│   └── models.yaml                 # Provider configs, aliases, and free-tier quota limits
├── docs/
│   ├── images/                     # Placeholder directory for Streamlit screenshots
│   ├── reference/                  # Reference design specifications
│   ├── schemas/                    # Generated UACP/JSON-RPC JSON Schema definitions
│   ├── tutorials/                  # Step-by-step developer guides (01 through 04)
│   ├── ARCHITECTURE.md             # Subsystem blueprints, security model, and scoring
│   ├── DECISIONS.md                # Architectural Decision Records (D-1 through D-34)
│   ├── DEMO_SCRIPT.md              # 7-stage evaluation and presentation walkthrough
│   ├── EVAL_RESULTS.md             # Benchmark metrics, precision/recall, and overhead
│   ├── SCL_SPEC.md                 # Semantic Context Layer language specification
│   ├── UACP_SPEC.md                # Unified Agent Communication Protocol specification
│   └── index.md                    # MkDocs documentation home page
├── examples/
│   ├── data/
│   │   ├── ground_truth.json       # Expected forensic anomalies for challenge evaluation
│   │   ├── ledger_clean.json       # Clean synthetic double-entry ledger
│   │   ├── ledger_with_anomalies.json # Ledger seeded with double-entry anomalies
│   │   └── make_ledger.py          # Deterministic ledger generator & baseline verifier
│   ├── recorded/
│   │   └── validation_challenge_offline.json # Recorded fixture for offline replay
│   ├── beta_mitigator.scl          # Agent Beta remediation sandbox contract
│   ├── financial_auditor.scl       # Agent Alpha forensic audit contract
│   ├── run_validation_challenge.py # Validation challenge helper entry point
│   ├── task_planner.scl            # Task decomposition and complexity scoring contract
│   └── task_worker.scl             # Subtask execution worker contract
├── frontend/
│   ├── app.py                      # Streamlit 4-page interactive studio
│   └── helpers.py                  # UI formatting and session state helpers
├── scripts/
│   ├── eval.py                     # Multi-suite benchmark evaluation script
│   └── run_alpha_only.py           # Alpha standalone execution helper
├── src/uacp/
│   ├── adapters/                   # Provider isolation (Gemini, Groq, Ollama, Fake)
│   ├── agents/                     # Alpha, Beta, Task Division, and Sandbox modules
│   ├── memory/
│   │   ├── whiteboard/             # In-memory and SQLite backends with SHA-256 chain
│   │   └── knowledge/              # SQLite triple-store with Contradiction Resolver
│   ├── observability/              # Distributed tracing context, logging, and quotas
│   ├── protocol/                   # Messages, router, circuit breaker, and negotiation
│   ├── runner/                     # Pipeline execution runners and loop demo
│   ├── scl/                        # Lexer, parser, AST, binder, and schema tools
│   ├── server/                     # FastAPI JSON-RPC 2.0 and WebSocket server
│   └── cli.py                      # Rich Typer CLI console commands (scl, uacp)
├── tests/
│   ├── unit/                       # Protocol, SCL, security, and property-based tests
│   ├── integration/                # Cross-provider adapter contracts and HTTP server
│   └── e2e/                        # End-to-end multi-agent pipeline validation
├── .env.example                    # Template environment file for free-tier keys
├── AGENTS.md                       # Master architectural constraints and working rules
├── CHANGELOG.md                    # Release milestones and version history
├── CONTRIBUTING.md                 # Coding guidelines, architectural rules, and test setup
├── LICENSE                         # MIT License
├── mkdocs.yml                      # MkDocs documentation site configuration
└── pyproject.toml                  # Package dependencies, build targets, and tool config
```

---

## Verification & Testing

```powershell
# Run full offline test suite with coverage enforcement (>= 85%)
pytest -m "not live" --cov=src/uacp/scl --cov=src/uacp/protocol --cov-fail-under=85

# Linting and static type checking
ruff check src/ tests/
ruff format --check src/ tests/
mypy src/uacp/
```

---

## License

This project is licensed under the [MIT License](LICENSE).
