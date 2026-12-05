# System Architecture Blueprint

This document details the architectural blueprints, data flow pipelines, security defenses, and subsystem interactions of the **UACP-SCL** framework.

---

## 1. Subsystem Overview & Responsibilities

UACP-SCL is organized into five decoupled subsystems:

```mermaid
flowchart TD
    subgraph SCL["Semantic Context Layer (SCL)"]
        Parser["Parser & Lexer"] --> AST["AST Generator"]
        AST --> Binder["Context Binder (XML Escaping)"]
        Binder --> Normalizer["Schema Normalizer (OpenAPI / JSON Schema)"]
    end

    subgraph Adapters["Provider Isolation Layer"]
        Normalizer --> Adapter["Adapter Base (QuotaGuard + Retry)"]
        Adapter --> Gemini["GeminiAdapter (google-genai)"]
        Adapter --> OpenAICompat["OpenAICompatAdapter (Groq/OpenRouter)"]
        Adapter --> Ollama["OllamaAdapter (Local REST)"]
    end

    subgraph UACP["Unified Agent Communication Protocol (UACP)"]
        Router["UACP Router (JSON-RPC 2.0)"]
        CB["Circuit Breaker (Max 5 Hops & Cycle Detection)"]
        Registry["Capability Registry (Heartbeat & Ranking)"]
        Router <--> CB
        Router <--> Registry
    end

    subgraph Agents["Autonomous Agents"]
        Alpha["Agent Alpha (Forensic Auditor & Planner)"]
        Beta["Agent Beta (Remediation Engineer & Sandbox)"]
        Alpha <--> Router
        Beta <--> Router
    end

    subgraph Memory["Memory & Knowledge Subsystems"]
        WB["Ephemeral Whiteboard (SHA-256 Hash Chain)"]
        KS["Persistent Knowledge Store (Vector Triple Store)"]
        CR["Contradiction Resolver (Recency / Certainty Scoring)"]
        KS <--> CR
        Agents <--> WB
    end
```

| Subsystem | Key Components | Core Responsibilities |
| :--- | :--- | :--- |
| **SCL** | `lexer.py`, `parser.py`, `ast.py`, `context.py`, `validate.py` | Declarative XML parsing, variable interpolation with prompt-injection escaping, and schema normalization across LLM providers. |
| **Adapters** | `base.py`, `gemini.py`, `openai_compat_adapter.py`, `ollama_adapter.py`, `enforcer.py`, `registry.py` | Provider SDK isolation, sliding-window `QuotaGuard`, structured outputs, and multi-turn schema repair (`invoke_with_repair`). |
| **UACP Protocol** | `messages.py`, `jsonrpc.py`, `router.py`, `circuit_breaker.py`, `capabilities.py`, `negotiation.py`, `handoff.py`, `transport/` | JSON-RPC 2.0 routing (in-process & HTTP), 5-hop runaway prevention, capability discovery, bilateral difficulty negotiation, and verified session handoff. |
| **Server & Observability** | `server/app.py`, `observability/tracing.py`, `observability/logging.py`, `observability/quota.py` | FastAPI HTTP/WebSocket server for multi-process topologies, OpenTelemetry-aligned `Span` tracing, secret-scrubbed logs, and quota reporting. |
| **Agents** | `base.py`, `alpha_research.py`, `beta_execution.py`, `task_division.py`, `sandbox.py` | Persona contract execution, batch chunking, AST-validated subprocess sandboxing, and complexity-based task division (`low` 1–4, `medium` 5–6, `high` 7–10). |
| **Memory** | `whiteboard/`, `knowledge/store.py`, `knowledge/resolver.py`, `knowledge/embeddings.py` | Ephemeral SHA-256 state auditing with observer mode protection; long-term vector triple-store with multi-factor contradiction resolution. |

---

## 2. End-to-End Data Flows

### Pipeline 1: Forensic Validation Challenge Pipeline

The forensic challenge benchmarks multi-agent discovery and remediation against synthetic financial anomalies:

```mermaid
sequenceDiagram
    autonumber
    participant CLI as Runner / CLI
    participant WB as Ephemeral Whiteboard
    participant Alpha as Agent Alpha (Gemini)
    participant Router as UACP Router / Breaker
    participant Beta as Agent Beta (Groq)
    participant Sandbox as Execution Sandbox

    CLI->>WB: Initialize session & write synthetic ledger
    CLI->>Alpha: Invoke forensic audit (SCL: financial_auditor.scl)
    Alpha->>Alpha: Batch chunking & anomaly detection
    Alpha->>WB: Write findings ("findings.v1") & update SHA-256 hash
    
    Alpha->>Router: send(uacp.task_delegation, session_ref, instructions)
    Note over Router: Circuit Breaker: Hop 0 -> 1<br/>Check cycle detection & anti-spoofing
    Router->>Beta: Deliver delegation request

    Beta->>WB: Read "findings.v1" & verify hash chain integrity
    Beta->>Beta: Generate remediation code
    Beta->>Sandbox: Execute code in isolated subprocess (python -I)
    Sandbox-->>Beta: Execution output & verification
    Beta->>WB: Write mitigation report ("final_report.v1")
    
    Beta->>Router: send(uacp.task_result, status=success)
    Router->>Alpha: Deliver task result (Hop 1 -> 2)
    Alpha-->>CLI: Complete audit & remediation metrics
```

### Pipeline 2: Complexity-Based Multi-Agent Task Division

When decomposing an arbitrary high-level objective:

```mermaid
sequenceDiagram
    autonumber
    participant Coord as Task Division Coordinator
    participant Alpha as Agent Alpha (Planner Tier)
    participant Router as UACP Router
    participant Beta as Agent Beta (Fast Tier)
    participant WB as Shared Whiteboard

    Coord->>Alpha: Prompt: Decompose objective into DAG subtasks
    Alpha->>Alpha: Generate Subtask list with Complexity Scores (1..10)
    Alpha-->>Coord: TaskPlan (topologically sorted DAG)
    Coord->>WB: Store "task_plan.v1" & record state tip

    loop For each Subtask in topological dependency order
        Coord->>Router: send(uacp.negotiate, proposal)
        alt Complexity >= 7 (High Complexity)
            Router->>Alpha: Route to Deep Tier
            Alpha-->>Router: uacp.negotiate (accept)
            Coord->>Alpha: Execute subtask using Whiteboard inputs
            Alpha->>WB: Write "subtask_result.<id>" & advance hash chain
        else Complexity < 7 (Low / Medium Complexity)
            Router->>Beta: Route to Fast Tier
            Beta-->>Router: uacp.negotiate (accept)
            Coord->>Beta: Execute subtask via worker SCL
            Beta->>WB: Write "subtask_result.<id>" & advance hash chain
        end
    end

    Coord->>WB: Merge deliverables into "merged_result.v1" & "division_summary.v1"
    WB-->>Coord: Complete verified execution summary
```

---

## 3. Persistent Knowledge Store & Contradiction Resolution

The Persistent Knowledge Store (`src/uacp/memory/knowledge/store.py`) and Contradiction Resolver (`src/uacp/memory/knowledge/resolver.py`) provide persistent, evidence-backed fact storage and contradiction handling across multi-agent workflows.

### 3.1 Contradiction Detection Rules

When a fact is added via `store.add_fact()`, conflict candidates are identified against active facts in SQLite using two complementary rules:
1. **Exact Triple Mismatch:** Active facts sharing the exact normalized $(subject, predicate)$ pair but having a different $object$ value.
2. **High Semantic Similarity:** Active facts with different $object$ values whose embedding cosine similarity exceeds `similarity_threshold` (default `0.85`).
3. **Optional LLM Arbitration:** When `use_llm_judge=True` and an adapter is configured, candidates can be pre-screened by an LLM returning `{"contradicts": bool, "reason": str}`. If the judge evaluates that no contradiction exists, resolution is marked `not_contradictory` and both facts remain `active`.

### 3.2 Scoring Formula

When a contradiction is confirmed, each competing fact ($A$ and $B$) is assigned a composite reliability score:

$$\text{score} = w_{\text{recency}} \times \text{recency} + w_{\text{certainty}} \times \text{certainty} + w_{\text{source}} \times \text{source\_reliability}$$

- **Recency Decay:**
  $$\text{recency} = 0.5^{(\text{age\_days} / \text{half\_life\_days})}$$
  where $\text{age\_days} = \max(0, (\text{now} - \text{created\_at}) / 86400)$ computed via an injectable clock.
- **Certainty:**
  $$\text{certainty} = \text{confidence} \times \text{mean\_cosine\_similarity}(\text{fact\_embedding}, \text{evidence\_embeddings})$$
  If a fact has no supporting evidence items, certainty defaults directly to `confidence`.
- **Source Reliability:**
  $$\text{source\_reliability} = \text{source\_priors.get}(\text{source\_agent}, \text{default\_source\_prior})$$
  Configurable per agent identifier.

#### Default Configuration Weights (`config/models.yaml`)
- Recency weight ($w_{\text{recency}}$): `0.4`
- Certainty weight ($w_{\text{certainty}}$): `0.5`
- Source reliability weight ($w_{\text{source}}$): `0.1`
- Half-life ($\text{half\_life\_days}$): `30.0` days
- Decision margin ($\text{margin}$): `0.15`
- Semantic similarity threshold: `0.85`
- Default source prior: `0.5`

### 3.3 State Transitions & Decision Rules

Resolution applies deterministic thresholding to the score differential:

$$\Delta = |\text{score}_a - \text{score}_b|$$

1. **Clear Winner ($\Delta \ge \text{margin}$):**
   - The higher-scoring fact remains/becomes status `'active'`.
   - The lower-scoring fact transitions to status `'superseded'` with `valid_to` stamped to the resolution time.
   - The decision is logged in the `conflicts` table as `resolution = "winner:<id>;loser:<id>"`.
2. **Ambiguous / Tie ($\Delta < \text{margin}$):**
   - Both competing facts transition to status `'disputed'`.
   - The pair is logged in `conflicts` with `resolution = "disputed"` and `resolved_at = NULL`.
   - Disputed facts are queued for manual inspection via `resolver.review_queue()`.
3. **Manual Adjudication:**
   - Operators can invoke `manual_resolve(conflict_id, winner_fact_id)`.
   - The selected winner transitions to `'active'`, the opposing fact transitions to `'superseded'` with `valid_to`, and the conflict record is updated with `method = "manual"`, removing it from the active review queue.
4. **History Preservation Rule:**
   - Facts in the knowledge store are strictly append-only and never deleted.
   - Status updates (`active` $\rightarrow$ `superseded` / `disputed`) update metadata without purging provenance or historical snapshots.

---

## 4. Defense-in-Depth Security Model

UACP-SCL enforces multi-layered defense to secure agents against untrusted data and malicious inputs:

### 4.1 SCL Variable Prompt-Injection Sanitization
When runtime values are bound to `<variable>` tags, all XML tag characters are escaped (`<` $\rightarrow$ `&lt;`, `>` $\rightarrow$ `&gt;`). This prevents runtime data (such as user-submitted transactions or comments) from injecting rogue `</identity>` tags, overriding agent personas, or injecting fake few-shot examples.

### 4.2 Untrusted Whiteboard Artifact Interpolation
Whiteboard state data is treated as untrusted runtime content. When constructing agent prompts from Whiteboard artifacts, data is interpolated strictly through `<variable>` mechanisms or typed schemas rather than direct string concatenation into system instructions.

### 4.3 Subprocess & AST Execution Sandbox
Code generated by remediation agents (Agent Beta) is executed inside a hardened sandbox:
1. **AST Static Checks (`static_check`):** Inspects the Python AST before execution, rejecting prohibited modules (`os`, `sys`, `subprocess`, `socket`, `shutil`), dangerous built-ins (`eval`, `exec`, `globals`, `locals`, `__import__`), and dunder introspection (`__subclasses__`, `__bases__`).
2. **Subprocess Isolation:** Executes via `python -I` (isolated mode, ignoring user environment and site-packages) with a stripped environment dictionary containing zero API keys or host credentials.
3. **Resource Caps:** Enforces strict execution timeouts (`timeout_s=5.0`) and maximum output capture limits (64 KB).

### 4.4 Cryptographic SHA-256 Hash Chain & Observer Mode Protection
- **Hash Chain:** Every Whiteboard write calculates an SHA-256 digest over canonical JSON:
  $$\text{hash}_n = \text{SHA256}(\text{hash}_{n-1} \,\|\, \text{canonical\_json}(\text{state}_n))$$
  Any out-of-band database mutation breaks chain validation (`verify_chain() == False`), rejecting handoffs and halts.
- **Observer Write Blocking:** When an agent relinquishes ownership via `uacp.handoff`, it transitions to observer mode (`is_observer=True`). The backend strictly rejects subsequent write calls (`put`, `write_model`), preventing split-brain mutations.

### 4.5 Secret & Credential Scrubbing
Structured loggers (`structlog`) and observability tracing recursively sanitize payloads, scrubbing API keys (`AIzaSy...`, `gsk_...`, `sk-...`), bearer tokens, and sensitive dictionary keys (`key`, `secret`, `password`, `token`) before console output, JSONL persistence, or frontend rendering.

---

## 5. Free-Tier Quota & Rate Limit Protection

UACP-SCL is engineered from the ground up to operate reliably on free-tier LLM endpoints without incurring costs or getting blocked:

1. **`QuotaGuard` Sliding Windows:** Tracks RPM, TPM, and daily request budgets configured in `config/models.yaml`. If limits are approached, `QuotaGuard` either sleeps until the window clears or raises a recoverable `QuotaExceeded` exception.
2. **Authoritative Circuit Breaker (5-Hop Limit):** Prevents recursive agent-to-agent delegation loops. Authoritative hop counting is maintained on the Whiteboard; if `current_hop >= max_hops` (default 5), subsequent deliveries are rejected with error code `-32001` (`HOP_LIMIT_EXCEEDED`).
3. **Cycle Detection:** The Router computes SHA-256 fingerprints of `(sender, recipient, payload)`. If an identical transmission repeats 2 or more times, delivery is immediately halted.
4. **Pre-Flight Quota Warnings:** CLI runners display interactive quota confirmation prompts before live runs, estimating API calls and token budgets.
