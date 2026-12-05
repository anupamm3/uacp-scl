# Tutorial 1: Write Your First SCL Specification

In this tutorial, you will learn how to author an agent definition using the **Semantic Context Layer (SCL)**, validate its syntax, inspect its Abstract Syntax Tree (AST), bind runtime data, and compile it for LLM execution without vendor lock-in.

---

## 1. What is SCL?

Prompts in multi-agent architectures are frequently fragmented across Python strings, Jinja templates, or provider-specific SDK parameters. SCL provides a declarative, XML-like domain-specific format that cleanly encapsulates:
- Agent Identity & Persona (`<identity>`)
- Runtime Data Variables (`<variable>`)
- Few-Shot Demonstrations (`<example>`)
- Structured Output Expectations (`<output>`)

---

## 2. Writing a Specification (`analyzer.scl`)

Create a file named `analyzer.scl`:

```xml
<scl version="1">
  <identity profile="security_analyst" tone="objective, formal">
    You are an automated application security auditor. Review the provided runtime configuration and access logs to identify suspicious activity or configuration defects.
  </identity>

  <variable name="system_config" source="runtime.payload.config" type="json">
    Active System Configuration:
    {{system_config}}
  </variable>

  <variable name="log_entries" source="runtime.payload.logs" type="json">
    Access Logs for Audit:
    {{log_entries}}
  </variable>

  <example pair="true">
    <input>
      Config: {"debug_mode": true, "allow_anonymous": true}
      Logs: [{"ip": "192.168.1.5", "action": "admin_login", "status": "200"}]
    </input>
    <output>
      Finding: Anonymous admin login permitted with debug mode enabled.
      Severity: high
    </output>
  </example>

  <output format="json_schema" strict="true">
    {
      "$schema": "http://json-schema.org/draft-07/schema#",
      "type": "object",
      "required": ["findings", "status", "risk_score"],
      "properties": {
        "status": { "type": "string", "enum": ["clean", "suspicious", "compromised"] },
        "risk_score": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "findings": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["severity", "description"],
            "properties": {
              "severity": { "type": "string", "enum": ["low", "medium", "high", "critical"] },
              "description": { "type": "string" }
            }
          }
        }
      }
    }
  </output>
</scl>
```

---

## 3. Linting and Syntax Validation

Run `scl lint` to check for syntax errors, unescaped tags, or unmatched variable placeholders:

```bash
scl lint analyzer.scl
```

If the document contains syntax errors, the linter prints a highlighted source caret indicating the exact line and column:

```bash
# Enforce strict linting (failing on warnings)
scl lint analyzer.scl --strict
```

---

## 4. Inspecting the Abstract Syntax Tree (AST)

You can view the parsed AST as a Rich terminal tree or export it as JSON:

```bash
# Visual tree view
scl ast analyzer.scl

# Formatted JSON AST
scl ast analyzer.scl --json
```

---

## 5. Binding Data & Compiling Offline

Create a sample data file `data.json`:

```json
{
  "runtime": {
    "payload": {
      "config": { "debug_mode": false, "ssl_enforced": true },
      "logs": [
        { "ip": "10.0.0.12", "action": "login", "status": "failed" },
        { "ip": "10.0.0.12", "action": "login", "status": "failed" },
        { "ip": "10.0.0.12", "action": "login", "status": "success" }
      ]
    }
  }
}
```

Now compile the document for an adapter target (`alpha_default` for Gemini, `beta_default` for Groq, or `fake` for zero-dependency testing) without sending any network requests:

```bash
# Compile offline (requires gemini / openai-compat extras for provider aliases, or use --alias fake)
scl compile analyzer.scl --alias fake --data data.json --user-message "Audit these logs"
scl compile analyzer.scl --alias alpha_default --data data.json
```

### Security Note: Prompt Injection Escaping
When SCL binds variables from runtime data, all XML tag characters (`<` and `>`) are automatically sanitized into `&lt;` and `&gt;`. This prevents untrusted user inputs from breaking out of prompt structures or overriding agent identity.
