# UACP-SCL Final Pre-Demo Verification Checklist

Status recorded from direct verification in this workspace (do not treat unchecked caveats as passing until resolved on the target machine).

- [x] **Automated tests green (`pytest`):**
  - `pytest tests/unit/test_frontend_helpers.py -v` -> **11 passed**.
  - `pytest -m "not live" --ignore=tests/integration/test_http_transport_server.py` -> **379 passed** (24 snapshots passed).
  - *Caveat:* `tests/integration/test_http_transport_server.py` requires the optional `[server]` dependency (`fastapi`), which is not installed in the current `.venv`.
- [x] **Lint and type checks clean (`ruff` & `mypy`):**
  - `ruff check src/ frontend/ tests/` -> **All checks passed**.
  - `mypy frontend/helpers.py tests/unit/test_frontend_helpers.py` -> **0 errors**.
  - `mypy frontend/app.py --ignore-missing-imports --disable-error-code=unused-ignore` -> **0 errors** (Streamlit stubs excluded since `streamlit` lives outside `.venv`).
- [x] **No API keys leaked anywhere in the repository, `results/`, or `examples/recorded/`:**
  - Secret pattern scan (`AIzaSy...`, `gsk_...`, `sk-...`, `Bearer ...`) across `results/`, `examples/recorded/`, `frontend/`, `config/`, and `docs/` returned **0 hits**.
- [x] **`.env` is git-ignored:**
  - `.gitignore` contains `.env`, and `git check-ignore -v .env` exited `0` (`.gitignore:2:.env`).
- [x] **Offline demos work with the network off:**
  - `scl lint` on a broken `.scl` snippet exited `1` with line/column caret diagnostics; `scl lint examples/financial_auditor.scl` and `scl ast examples/financial_auditor.scl` exited `0`.
  - `scl compile examples/financial_auditor.scl --alias alpha_default --data ...` and `--alias beta_default` exited `0` with zero keys printed.
  - `uacp.cli:uacp_app` commands (`run divide-task --offline`, `run validation-challenge --offline`, `run loop-demo --max-hops 5`, `benchmark run --dry-run --sizes small --repeats 1`) all exited `0`.
  - Streamlit UI (`frontend/app.py`) rendered and executed the Replay task pipeline cleanly via `streamlit.testing.v1.AppTest` (`0` exceptions, `3` tabs, `5` metrics).
  - *Caveat:* The existing `.venv/Scripts/uacp.exe` wrapper had a stale `uacp = uacp.cli:app` entry point from an earlier editable install; re-run `pip install -e ".[dev,gemini,openai-compat,ui]"` so `uacp` invokes `uacp.cli:uacp_app`.
- [x] **Recorded runs present:**
  - [`examples/recorded/validation_challenge_offline.json`](../examples/recorded/validation_challenge_offline.json) exists and runs offline.
  - [`examples/recorded/task_division_offline.json`](../examples/recorded/task_division_offline.json) exists with SHA-256 request hashes for `ledger_audit` (`small`, `medium`, `large`), `mixed_text`, and `simple_single`.
- [x] **README commands verified by actually running them:**
  - All CLI commands in [`README.md`](../README.md) were executed and verified (`scl lint`, `scl ast`, `scl compile`, `uacp_app` offline commands, `ruff`, `mypy`, `pytest`, and Streamlit `AppTest`).
  - *Live API caveat:* During testing, `alpha_default` in `config/models.yaml` (`gemini-2.0-flash`) returned a `404` model-unavailable error from the Gemini API; update `config/models.yaml` to a currently active free-tier model ID before live evaluation.
