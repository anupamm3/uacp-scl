# Contributing to UACP-SCL

Thank you for your interest in contributing to UACP-SCL (Unified Agent Communication Protocol & Semantic Context Layer).

---

## Hard Architectural Rules

When contributing to UACP-SCL, the following core constraints must always be respected:

1. **Free APIs Only by Default**:
   - Google Gemini API (free tier key).
   - Groq (OpenAI-compatible free tier endpoint).
   - Optional local Ollama or free OpenRouter models.
   - **Never require a paid service or proprietary credentials.**
2. **Provider Isolation**:
   - No LLM provider SDK imports (`google.genai`, `openai`, etc.) outside `src/uacp/adapters/`.
3. **Configuration & Secrets**:
   - Never hardcode API keys, secrets, or model names in code.
   - Keys must come from environment variables (`.env`, git-ignored).
   - Model names and alias mappings belong in `config/models.yaml`.
4. **Offline & Deterministic Tests**:
   - Tests must never call live external network APIs by default.
   - Use `FakeAdapter`, `httpx.MockTransport`, or recorded fixtures.
   - Any test requiring real API connectivity must be explicitly decorated with `@pytest.mark.live` and is excluded from default test runs.
5. **Quality & Typing**:
   - Python 3.11+ required.
   - Strict type hints throughout, with Pydantic v2 data models.
   - Zero linter (`ruff`) or type check (`mypy`) errors.

---

## Development Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-org/uacp-scl.git
   cd uacp-scl
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On Linux/macOS:
   source .venv/bin/activate
   ```

3. **Install dependencies in editable mode:**
   ```bash
   pip install -e ".[dev]"
   ```

4. **Set up environment variables:**
   ```bash
   cp .env.example .env
   ```
   Add free API keys (`GEMINI_API_KEY`, `GROQ_API_KEY`) if testing live provider invocations.

---

## Verification Commands

Before submitting code, ensure all local checks pass:

```bash
# 1. Format and lint checks
ruff check .
ruff format --check src/ tests/

# 2. Static type checking
mypy src/uacp/

# 3. Fast offline test suite with coverage enforcement (>= 85%)
pytest -m "not live" --cov=src/uacp/scl --cov=src/uacp/protocol --cov-fail-under=85

# 4. Property-based tests
pytest tests/unit/test_properties.py

# 5. Security test pack
pytest tests/unit/test_security.py
```

---

## Pull Request Guidelines

- Implement features with corresponding unit tests alongside the code.
- If modifying specifications or design contracts, document the architectural rationale in `docs/DECISIONS.md`.
- Keep modules focused with single responsibilities and no global mutable state.
