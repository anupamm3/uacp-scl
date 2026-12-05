# UACP-SCL Evaluator Demo Walkthrough

Follow these six numbered steps in order during a live evaluation. Every step runs cleanly offline except optional live comparisons when `.env` keys and internet access are available.

---

## 1. Lint a Broken SCL File (`scl lint`)

Create a deliberately broken SCL snippet with mismatched tags and run `scl lint`:

```powershell
python -c "from pathlib import Path; Path('broken_demo.scl').write_text('<scl>\n  <identity profile=\'demo\'>Hello</wrong>\n</scl>\n', encoding='utf-8')"
scl lint broken_demo.scl
```

**What to point out & say:**
- `scl lint` catches structural errors deterministically before any LLM call runs.
- It exits with code `1` and points to the exact line, column, and source caret (`^`) where `</wrong>` failed to match `<identity>`.
- Now lint a valid contract to contrast:
  ```powershell
  scl lint examples/financial_auditor.scl
  python -c "from pathlib import Path; Path('broken_demo.scl').unlink(missing_ok=True)"
  ```

---

## 2. Compile One SCL File for Two Providers (`scl compile`)

Prepare a 5-row sample ledger payload and compile `examples/financial_auditor.scl` for Google Gemini (`alpha_default`) and Groq (`beta_default`):

```powershell
python -c "import json, pathlib; ledger = json.loads(pathlib.Path('examples/data/ledger_with_anomalies.json').read_text(encoding='utf-8')); pathlib.Path('ledger_input.json').write_text(json.dumps({'runtime': {'payload': {'ledger_v1': ledger[:5]}}}), encoding='utf-8')"
scl compile examples/financial_auditor.scl --alias alpha_default --data ledger_input.json
scl compile examples/financial_auditor.scl --alias beta_default --data ledger_input.json
```

**What to point out & say:**
- One `.scl` contract compiles into two provider-native payloads with zero code changes (`system` instruction + normalized OpenAPI schema for Gemini vs. OpenAI messages + strict schema for Groq).
- All model IDs come from `config/models.yaml`, and no API keys appear in the compiled output.
- Clean up the temporary input file afterward:
  ```powershell
  python -c "from pathlib import Path; Path('ledger_input.json').unlink(missing_ok=True)"
  ```

---

## 3. Trigger the Circuit Breaker at Hop 5 (`uacp run loop-demo`)

Run two scripted agents that bounce `uacp.task_delegation` messages back and forth indefinitely:

```powershell
uacp run loop-demo --max-hops 5
```

**What to point out & say:**
- Each delivery increments the authoritative hop counter stored on the Whiteboard (and verifies the message's advisory hop count against spoofing).
- At **Hop 5**, the `CircuitBreaker` trips (`HopLimitExceeded`, JSON-RPC error code `-32001`), writes a `session.halted` event, and blocks all further deliveries.
- The demo exits `0` because halting a runaway loop at hop 5 is the expected safety outcome.

---

## 4. Launch the Streamlit App in Replay Mode with the Ledger Task

Start the Streamlit UI:

```powershell
streamlit run frontend/app.py
```

**Walkthrough in the browser:**
1. **Sidebar:**
   - Confirm **Execution mode** is set to **Replay recorded run** (zero network calls; if keys are missing, **Live** is automatically disabled with a clear message and never shows keys).
   - Point out **Registered Agents** (`alpha` at level `5/5`, `beta` at level `3/5`) read from `CapabilityRegistry` and `config/models.yaml`.
   - Open the **Decision rules** expander and show the 1–5 difficulty rubric, deterministic adjustments (`input_size`, `needs_code`, `has_dependencies`), assignment tie-breakers, and negotiation/hop limits (`max 2 rounds`, `5 hops`) loaded from `config/decision_rules.yaml`.
2. **Tab 1 — `Run a task`:**
   - Select **Ledger audit & remediation (with dataset size)** and pick **`large`** (60 entries; or compare **`small`** vs **`large`** to highlight how `input size (+1)` adjusts difficulty from `4` to `5`).
   - Click **Run**.
   - Watch the four `st.status` stages update (`Plan`, `Assign`, `Execute`, `Merge`) and point out:
     - **Plan table:** `AI Difficulty` vs `Adjusted Difficulty` (`1..5` progress bars) and `Adjustment Reasons` (`input size (+1)`, `needs code (+1)`, `has dependencies (+1)`).
     - **Assignment table:** `subtask-1` goes to `alpha` (`difficulty 5 is within level 5; strengths match audit, analysis; load 0; accepted in 1 round`), while `beta` is listed under *Other Candidates Considered* with `level too low`. `subtask-2` goes to `beta` (`difficulty 3 is within level 3; strengths match code_generation, execution; load 0; accepted in 1 round`).
     - **Message Timeline & Circuit Breaker:** Shows each JSON-RPC hop (`1..4`), sender, recipient, and intent under the `5`-hop limit.
     - **Merged Result & Metric Cards:** Total time, total tokens, LLM calls, repairs, hops, plus the per-agent table showing `alpha` and `beta`.

---

## 5. Inspect the Benchmark Tab (`Multi-agent vs single-agent`)

Switch to the **`Multi-agent vs single-agent`** tab in Streamlit:

**What to point out & say:**
1. **Data Source & Banner:** Show the exact loaded file (`results/benchmark_results.json` or `results/DRYRUN_benchmark_results.json` via the latest pointer), UTC timestamp, and models used. If dry-run results are loaded, point out the explicit **DRY RUN** banner confirming `FakeAdapter` data is never disguised as live performance.
2. **Size Selector, Table & Charts:** Switch between `small`, `medium`, and `large` to inspect mean and `(min to max)` ranges across repeats for `Active Time (s)`, `Total Tokens`, `Strong-Model Tokens`, `LLM Calls`, `Schema Pass Rate`, `Detection F1`, and `Fix Rate`, along with the four `st.bar_chart` comparisons.
3. **Computed Verdict:** Point out the **Verdict** computed directly by `uacp.benchmark.report` (including both `Better on` and `Worse on` bullets — never written by hand).
4. **Live Single Comparison (Optional when Live mode is enabled):** Click **Run one live comparison on the task from the first tab** to show the worst-case maximum LLM call estimate and confirmation gate before any live API call runs.

---

## 6. Fallback If the Internet Fails

If Wi-Fi drops or free-tier rate limits are hit during the presentation:

1. **In Streamlit:** Ensure **Replay recorded run** is selected in the sidebar. Every example task (`ledger_audit` small/medium/large, `mixed_text`, `simple_single`) and the benchmark tab run **100% locally** from [`examples/recorded/task_division_offline.json`](../examples/recorded/task_division_offline.json) and `results/` with zero network access.
2. **In the terminal:** Run any of the offline CLI equivalents:
   ```powershell
   uacp run divide-task --offline
   uacp run validation-challenge --offline
   uacp run loop-demo --max-hops 5
   uacp benchmark run --dry-run
   ```
