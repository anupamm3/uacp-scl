# UACP-SCL Documentation

**Unified Agent Communication Protocol & Semantic Context Layer**

---

Welcome to the technical documentation for **UACP-SCL**, a vendor-neutral framework designed for robust, verifiable, and loop-safe multi-agent systems.

## Core Pillars

1. **Semantic Context Layer (SCL):**
   - Declarative XML-like domain language (`<scl>`) standardizing agent personas, prompt variables, few-shot examples, and strict JSON schemas.
   - Provider-neutral request compilation eliminating vendor lock-in across Gemini, OpenAI, Groq, OpenRouter, and Ollama.
   - Defense-in-depth variable binding with automatic XML-injection escaping.

2. **Unified Agent Communication Protocol (UACP):**
   - Standardized JSON-RPC 2.0 message envelope for agent-to-agent collaboration (`uacp.<intent>`).
   - Authoritative Circuit Breaker enforcing a 5-hop runaway ceiling and cycle termination.
   - Dynamic capability discovery and bilateral constraint negotiation (`uacp.negotiate`).
   - Cryptographically audited session handoff (`uacp.handoff`) with observer mode write protection.

3. **Memory & State Integrity:**
   - Ephemeral Whiteboard backed by SQLite or in-memory state with SHA-256 tamper-evident hash chaining.
   - Persistent SQLite Knowledge Store with vector embeddings and multi-factor contradiction resolution.

4. **Complexity-Based Multi-Agent Task Planning & Division:**
   - Automated DAG decomposition scoring subtasks on a 1..10 scale.
   - Intelligent tier-based routing assigning complex tasks to deep-reasoning agents and routine tasks to fast, cost-efficient agents.

---

## Quick Navigation

- **[SCL Language Specification](SCL_SPEC.md)**: Grammar, attributes, and validation rules.
- **[UACP Protocol Specification](UACP_SPEC.md)**: Envelope models, JSON-RPC 2.0 error codes, and negotiation payloads.
- **[System Architecture](ARCHITECTURE.md)**: Component diagrams, security model, and scoring formulas.
- **[Design Decisions](DECISIONS.md)**: Comprehensive architectural record (D-1 through D-33).
- **[Evaluation Benchmark Report](EVAL_RESULTS.md)**: Forensic verification and multi-agent vs. single-agent performance.
- **[Presentation Demo Script](DEMO_SCRIPT.md)**: Copy-pasteable step-by-step evaluator walkthrough.
- **[Tutorials](tutorials/01_write_your_first_scl.md)**: Hands-on guides for developers.
