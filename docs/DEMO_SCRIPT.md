# UACP-SCL Presentation & Evaluator Demo Script

This script provides a step-by-step presentation walkthrough designed for evaluators, project reviews, and live demonstrations. It demonstrates the complete end-to-end capabilities of **UACP-SCL** (Unified Agent Communication Protocol & Semantic Context Layer) in both **100% offline mode** (zero API keys or internet needed) and **live mode** (free-tier endpoints).

---

## Preparation & Prerequisites

```powershell
# 1. Activate virtual environment
.venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# 2. Verify all offline checks pass (~55s)
pytest -m "not live" --cov=src/uacp/scl --cov=src/uacp/protocol --cov-fail-under=85
```

---

## Stage 1: Zero Vendor Lock-in (SCL Prompt Compilation)

### Goal:
Show that a single declarative `.scl` contract compiles down to provider-native request payloads across different LLM backends without altering agent code.

### Step 1.1: Inspect the SCL Contract
Open and examine `examples/financial_auditor.scl`.

**Talking Points to Highlight:**
- `<identity>`: Encapsulates persona, role, and tone.
- `<variable>`: Dotted-path runtime data binding with automatic XML-injection sanitization (`<` $\rightarrow$ `&lt;`, `>` $\rightarrow$ `&gt;`).
- `<example>`: Few-shot input/output examples.
- `<output format="json_schema" strict="true">`: Strict Draft-07 JSON Schema.

### Step 1.2: Validate and Inspect AST
```powershell
scl lint examples/financial_auditor.scl
scl ast examples/financial_auditor.scl
```
*Point out the Rich tree detailing AST nodes and strict schema diagnostics.*

### Step 1.3: Prepare Sample Input & Compile for Gemini vs. Groq
Wrap a slice of `examples/data/ledger_with_anomalies.json` into the runtime payload structure expected by `financial_auditor.scl` (`runtime.payload.ledger_v1`), then compile offline:

```powershell
python -c "import json, pathlib; ledger = json.loads(pathlib.Path('examples/data/ledger_with_anomalies.json').read_text(encoding='utf-8')); pathlib.Path('ledger_input.json').write_text(json.dumps({'runtime': {'payload': {'ledger_v1': ledger[:5]}}}), encoding='utf-8')"

# Target A: Google Gemini (alpha_default)
scl compile examples/financial_auditor.scl --alias alpha_default --data ledger_input.json

# Target B: Groq / OpenAI-Compatible (beta_default)
scl compile examples/financial_auditor.scl --alias beta_default --data ledger_input.json
```

**Talking Points to Highlight:**
- **Gemini Compilation:** `<identity>` maps into `system`; JSON Schema is normalized for Gemini OpenAPI compatibility (`normalize_schema_for("gemini", ...)` stripping unsupported Draft-07 keys).
- **Groq/OpenAI Compilation:** `<identity>` maps into system role context; JSON Schema is normalized with `"openai_strict"` (`additionalProperties: false`, all fields required).
- **Zero Lock-In & Secret Safety:** Neither Python code nor `.scl` prompt changed between providers, and no API keys appear in compiled output or logs.

---

## Stage 2: Complexity-Based Multi-Agent Task Planning & Division

### Goal:
Show two agents communicating over UACP to decompose a complex objective into a DAG of subtasks, score complexity (1–10), negotiate assignments, execute subtasks across cognitive tiers, and merge results on the Whiteboard.

### Step 2.1: Run Offline Task Division (Persisting Trace to SQLite for Stage 7)
```powershell
uacp run divide-task --offline --backend sqlite --db-path uacp_whiteboard.db
```

### Step 2.2: Live Execution (Optional with Free Keys in `.env`)
```powershell
uacp run divide-task --task "Conduct financial fraud investigation and automated remediation" --backend sqlite --db-path uacp_whiteboard.db --yes
```

**What to Point Out in the Console:**
1. **Decomposed Subtasks Table:**
   - Displays each subtask's ID, title, complexity score (`1..10`), tier (`HIGH`: 7–10, `MEDIUM`: 5–6, `LOW`: 1–4), assigned agent, and DAG dependencies.
2. **Cognitive Tiering:**
   - High complexity ($\ge 7$, forensic analysis and attestation) routes to **Agent Alpha** (Deep Tier / Gemini).
   - Low/Medium complexity ($< 7$, remediation code generation) offloads to **Agent Beta** (Fast Tier / Groq).
3. **Bilateral Negotiation & Authoritative Hops:** Agents exchange `uacp.negotiate` and `uacp.task_delegation` messages through the Router while tracking authoritative hops on the Whiteboard.
4. **Execution Summary:**
   - 100.0% completion rate with `merged_result.v1` and `division_summary.v1` persisted on the Whiteboard.
   - *(Note the session ID `wb-xxxxxxxxxxxx` printed in the trace output if you want to inspect it in Stage 7!)*

---

## Stage 3: Multi-Agent vs. Single-Agent Benchmark Evaluation

### Goal:
Review empirical benchmark numbers showing why complexity-aware multi-agent coordination outperforms monolithic single-agent prompts.

### Step 3.1: Execute Evaluation Benchmark Suite
```powershell
python scripts/eval.py --runs 5
```

### Step 3.2: Review Benchmark Highlights
Open `docs/EVAL_RESULTS.md` and highlight the comparison table:

| Evaluation Dimension | Multi-Agent (UACP-SCL) | Single-Agent Baseline | Improvement |
| :--- | :---: | :---: | :---: |
| **Subtask Completion Rate** | **100.0%** | 75.0% | **+25.0%** |
| **Schema Pass Rate** | **100.0%** | 100.0% | Complete reliability |
| **Average Repairs** | **0.0** | 0.4 | 0 schema repairs needed |
| **Complexity Token Offload** | **33.3%** | 0.0% | **33.3% shifted to fast tier** |
| **Runaway Loop Safety** | **Enforced (Hop 5 Halt)** | None (Unbounded risk) | Guaranteed safety |
| **Cross-Provider Parity** | **4/4 Providers Verified** | Single vendor lock-in | Fake, Gemini, Groq, Ollama |

**Talking Points to Highlight:**
- **Cost & Speed Efficiency:** Offloading 33.3% of tokens to the fast tier reduces expensive reasoning tokens while raising subtask completion from 75% to 100%.

---

## Stage 4: Multi-Agent Forensic Validation Challenge

### Goal:
Demonstrate Agent Alpha discovering planted ledger anomalies and Agent Beta mitigating them inside an isolated execution sandbox.

### Step 4.1: Run Offline / Replay Forensic Pipeline
```powershell
# Built-in offline fixture mode
uacp run validation-challenge --offline

# Or explicit recorded replay mode
uacp run validation-challenge --replay examples/recorded/validation_challenge_offline.json
```

### Step 4.2: Inspect Execution Output
**What to Point Out:**
- **Alpha Forensic Audit:** Achieves 100.0% precision and 100.0% recall against `examples/data/ground_truth.json` (`rounding_drift`, `duplicate_id`, `sign_flip`, `missing_counterpart`).
- **UACP Delegation:** Alpha sends a `uacp.task_delegation` JSON-RPC 2.0 message to Beta.
- **Beta Sandbox Execution:** Beta reads `"findings.v1"` from the Whiteboard, verifies cryptographic hash-chain integrity, generates Python remediation code, and runs it in an AST-checked `python -I` subprocess.
- **Mitigation Verification:** Baseline verifier confirms 100.0% anomaly mitigation (4/4 mitigated, 0 remaining).

---

## Stage 5: Runaway Loop Prevention (Circuit Breaker Demo)

### Goal:
Show how UACP halts infinite delegation loops and prevents runaway API token burn.

### Step 5.1: Run the Loop Demo
```powershell
uacp run loop-demo --max-hops 5
```

**What to Point Out in the Console:**
- `agent_ping` and `agent_pong` ping-pong task delegations back and forth.
- Authoritative hop counting increments against the Whiteboard at each hop.
- At **Hop 5**, the Circuit Breaker trips automatically:
  ```text
  CIRCUIT BREAKER TRIPPED
  Code: -32001
  Reason: HopLimitExceeded: authoritative hop 5 reached or exceeded max_hops 5
  ```
- Subsequent messages are blocked, and `"session.halted"` is recorded.

---

## Stage 6: Cryptographic Integrity & Contradiction Resolution

### Goal:
Demonstrate tamper-evident Whiteboard hash-chain detection, sandbox escape prevention, and multi-factor knowledge contradiction resolution.

### Step 6.1: Run Property and Security Test Suites
```powershell
# Cryptographic hash chain tamper detection, hop monotonicity & SCL invariants
pytest tests/unit/test_properties.py -v

# XML breakout sanitization & AST/subprocess sandbox escape pack
pytest tests/unit/test_security.py -v
```

**Talking Points to Highlight:**
- **SHA-256 Hash Chain (`verify_chain`):** Every Whiteboard write updates an SHA-256 hash chain over canonical JSON. Any out-of-band state mutation causes `verify_chain` to fail immediately (`is_valid == False`).
- **Contradiction Resolution (`KnowledgeStore` & `ContradictionResolver`):** Competing facts are scored by:
  $$\text{score} = 0.4 \times \text{recency} + 0.5 \times \text{certainty} + 0.1 \times \text{source\_reliability}$$
  When the margin exceeds `0.15`, the stronger fact supersedes the weaker one without deleting historical provenance.

---

## Stage 7: Distributed Tracing & Streamlit Dashboard

### Goal:
Show execution observability (`uacp trace`) and the interactive visual Streamlit studio.

### Step 7.1: View Execution Spans in CLI
Run `uacp trace` using the `SESSION_ID` printed during your Stage 2 SQLite run (e.g., `wb-xxxxxxxxxxxx`), or inspect any exported span JSONL file:

```powershell
# Replace <SESSION_ID> with the wb-... ID printed in Stage 2.1
uacp trace <SESSION_ID> --backend sqlite --db-path uacp_whiteboard.db

# Or inspect a span JSONL file directly:
# uacp trace --jsonl path/to/spans.jsonl
```
*Note: If a session only logged protocol/whiteboard events without OpenTelemetry `trace.span` entries, or when inspecting trace JSONL logs, `uacp trace` also displays API quota utilization metrics.*

### Step 7.2: Launch the Streamlit Dashboard
```powershell
streamlit run frontend/app.py
```

**Walk Through the 4 Pages in the Browser:**
1. **SCL Playground:** Interactive editor to lint `.scl` contracts, inspect AST trees, and view compiled payloads across providers side-by-side.
2. **Agent Pipeline:** Trigger offline replay/mock or live runs, inspect the Whiteboard key/value timeline, circuit-breaker hop gauge, and run metrics.
3. **Trace:** Load spans from `uacp_whiteboard.db` or JSONL uploads to inspect nested span hierarchies and free-tier quota utilization bars.
4. **About:** Architectural overview and protocol sequence diagrams.
