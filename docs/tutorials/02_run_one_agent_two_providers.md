# Tutorial 2: Run One Agent on Two Free Providers

One of the foundational design goals of UACP-SCL is **zero vendor lock-in**. You author an agent contract once in an `.scl` file, and compile or execute it across distinct LLM providers without changing a single line of agent code.

In this tutorial, you will compile and run an SCL contract across **Google Gemini**, **Groq (OpenAI-compatible)**, and **local Ollama**.

---

## 1. Provider Aliases in `config/models.yaml`

Providers, endpoints, and rate-limit metadata are managed centrally in `config/models.yaml`:

```yaml
providers:
  gemini:
    api_key_env: "GEMINI_API_KEY"
    capabilities:
      supports_native_schema: true
      supports_system_role: true
      max_context: 1048576

  groq:
    base_url: "https://api.groq.com/openai/v1"
    api_key_env: "GROQ_API_KEY"
    capabilities:
      supports_native_schema: true
      supports_system_role: true
      max_context: 131072

  ollama:
    base_url: "http://localhost:11434/v1"
    api_key_env: null
    capabilities:
      supports_native_schema: false
      supports_system_role: true
      max_context: 32768

aliases:
  alpha_default:
    provider: gemini
    model_id: "gemini-2.0-flash"
    limits:
      requests_per_minute: 15
      tokens_per_minute: 1_000_000
      daily_requests: 1500

  beta_default:
    provider: groq
    model_id: "openai/gpt-oss-20b"
    limits:
      requests_per_minute: 30
      tokens_per_minute: 6000
      daily_requests: 14400

  local_default:
    provider: ollama
    model_id: "PLACEHOLDER_OLLAMA_MODEL"
    limits:
      requests_per_minute: 120
      tokens_per_minute: 100_000
      daily_requests: null
```

Notice that:
- API keys are **never hardcoded**; they resolve dynamically from environment variables (`.env`, git-ignored).
- Model IDs live only in `config/models.yaml` (or environment variable overrides like `UACP_MODEL_ALPHA_DEFAULT_MODEL_ID`).
- Free-tier rate limits (`requests_per_minute`, `tokens_per_minute`, `daily_requests`) are enforced automatically by `QuotaGuard`.

> **Prerequisite for provider targets**: Ensure the optional SDK extras are installed (`pip install -e ".[gemini,openai-compat]"`), or use `--alias fake` for zero-dependency local testing.

---

## 2. Preparing Runtime Data

Create a runtime payload file `task_input.json` matching the variables declared in `examples/task_worker.scl` (`data.subtask` and `data.dependency_outputs`):

```json
{
  "data": {
    "subtask": {
      "id": "subtask-1",
      "title": "Check Ledger Balance",
      "description": "Verify whether debits equal credits in the Q1 batch."
    },
    "dependency_outputs": {}
  }
}
```

---

## 3. Compiling the Same Contract Across Providers (Offline)

`scl compile` executes offline without making network calls (provider SDK clients are initialized lazily only on invocation):

### Target A: Google Gemini (`alpha_default`)

```bash
scl compile examples/task_worker.scl --alias alpha_default --data task_input.json --user-message "Execute assigned subtask"
```

**What `GeminiAdapter` compiles:**
- Maps `<identity>` into the native `system` instruction (`system_instruction`).
- Maps `<example>` blocks into alternating `user` and `assistant` conversation turns.
- Normalizes the Draft-07 `<output format="json_schema">` using `normalize_schema_for("gemini", ...)` (stripping `$schema` and unsupported OpenAPI keywords).

### Target B: Groq / OpenAI-Compatible (`beta_default`)

```bash
scl compile examples/task_worker.scl --alias beta_default --data task_input.json --user-message "Execute assigned subtask"
```

**What `OpenAICompatAdapter` compiles:**
- Structures `<identity>` as a `{"role": "system"}` message.
- Converts `<example>` blocks into alternating `{"role": "user"}` and `{"role": "assistant"}` messages.
- Normalizes the schema via `normalize_schema_for("openai_strict", ...)` (`additionalProperties: false`, all properties listed in `required`).

### Target C: Local Ollama (`OllamaAdapter`)

For local execution with no cloud API key, configure `UACP_MODEL_LOCAL_DEFAULT_MODEL_ID` (e.g. from the [Ollama library](https://ollama.com/library)) or instantiate `OllamaAdapter(model_id=...)` pointing at your local OpenAI-compatible Ollama endpoint (`http://localhost:11434/v1`).

---

## 4. Running Invocations with Self-Repair (`scl run`)

When invoked via `scl run`, UACP wraps the adapter in `TrackingAdapter` and runs `invoke_with_repair`. If a provider returns invalid JSON or fails schema validation, validation errors are appended automatically to prompt a self-repair pass:

```bash
# Offline test invocation using deterministic FakeAdapter (zero API keys needed)
scl run examples/task_worker.scl --alias fake --data task_input.json --user-message "Execute assigned subtask"

# Live invocation against Gemini (requires GEMINI_API_KEY in .env)
scl run examples/task_worker.scl --alias alpha_default --data task_input.json --user-message "Execute assigned subtask"

# Live invocation against Groq (requires GROQ_API_KEY in .env)
scl run examples/task_worker.scl --alias beta_default --data task_input.json --user-message "Execute assigned subtask"
```

The CLI outputs the validated JSON payload alongside token accounting and repair count:

```text
Input tokens: 120
Output tokens: 45
Repairs: 0
```
