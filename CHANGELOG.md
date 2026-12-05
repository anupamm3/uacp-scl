# Changelog

All notable changes to the UACP-SCL project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.0] - 2026-11-30

### Initial Release: Unified Agent Communication Protocol & Semantic Context Layer

#### Semantic Context Layer (SCL)
- Custom tokenizer, recursive-descent AST parser, and validator for `<scl>` documents (`<identity>`, `<variable>`, `<example>`, `<output>`).
- Runtime context binding with dotted-path variable resolution and automatic XML escaping (`&lt;`, `&gt;`) to eliminate prompt injection vulnerabilities.
- Format-specific raw text parsing for Draft-07 JSON schemas inside `<output format="json_schema">`.
- Provider-specific schema normalizers for `"openai_strict"`, `"gemini"`, and `"plain"`.
- Automated output validation against JSON Schema with multi-turn self-repair (`invoke_with_repair`).

#### Unified Agent Communication Protocol (UACP)
- Standardized JSON-RPC 2.0 message transport wrapping `UACPMessage` envelopes with sortable unique IDs and UTC timestamps.
- Authoritative Circuit Breaker enforcing a 5-hop runaway loop limit, cycle detection, and session expiry (`-32001` to `-32005` error codes).
- Dynamic Capability Registry supporting agent heartbeats, load tracking, ranking heuristics, and complexity-based candidate filtering.
- Bilateral negotiation protocol (`uacp.negotiate`) for collaborative constraint resolution and difficulty adjustments.
- Session handoff protocol (`uacp.handoff`) with SHA-256 chain tip verification and backend-enforced observer write protection.
- FastAPI server (`uacp serve`) with WebSocket streaming and `HTTPTransport` for multi-process agent topologies.

#### Ephemeral Whiteboard & Persistent Knowledge Store
- Ephemeral Whiteboard supporting in-memory and SQLite backends with optimistic concurrency (`VersionConflict`).
- SHA-256 cryptographic hash chain verifying tamper-evident state transitions (`verify_chain`).
- Persistent SQLite triple-store (`KnowledgeStore`) supporting vector embeddings (SentenceTransformers & deterministic hash embeddings).
- Multi-factor contradiction resolver scoring recency decay, cosine evidence certainty, and source reliability priors.

#### Complexity-Based Task Planning & Division
- Automated DAG task decomposition (`TaskPlan`, `SubTask`) with 1..10 complexity scoring.
- Tier-based routing sending high-complexity subtasks to deep-reasoning models and low/medium tasks to fast execution models.
- Whiteboard artifact chaining merging distributed subtask results into coherent deliverables.

#### Observability & Developer Tools
- OpenTelemetry-aligned distributed tracing context (`Span`) with secret-scrubbed structured logging.
- Sliding-window quota tracker (`QuotaReporter`) monitoring RPM, TPM, and daily limits against `config/models.yaml`.
- Rich CLI suite (`scl lint`, `scl ast`, `scl compile`, `scl run`, `uacp run validation-challenge`, `uacp run divide-task`, `uacp run loop-demo`, `uacp trace`).
- Interactive Streamlit dashboard (`frontend/app.py`) for live pipeline inspection and replay analysis.
