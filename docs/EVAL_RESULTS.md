# UACP-SCL Evaluation Benchmark Report

> [!NOTE]
> **Evaluation Mode:** Offline Deterministic Mode (FakeAdapter / MockTransport)  
> **Benchmark Iterations:** 5 runs  
> **Generated:** 2026-11-30 07:00:53 UTC  
> **Framework:** UACP-SCL (Unified Agent Communication Protocol & SCL)

---

## Executive Summary

This report evaluates **UACP-SCL** across three comprehensive dimensions:
1. **Forensic Multi-Agent Pipeline Verification (Suite A):** Precision, recall, and mitigation.
2. **Multi-Agent vs. Single-Agent Benchmark (Suite B):** Task division vs. baseline.
3. **Cross-Provider Portability & Overhead (Suite C):** Zero-code-change across 4 adapters.

---

## Suite A: Forensic Validation Challenge Pipeline

| Metric | Measured Value | Target Baseline | Status |
| :--- | :---: | :---: | :---: |
| **Pipeline Schema Pass Rate** | **100.0%** | 100.0% | PASS |
| **Alpha Anomaly Precision** | **100.0%** | $\ge 90.0\%$ | PASS |
| **Alpha Anomaly Recall** | **100.0%** | $\ge 85.0\%$ | PASS |
| **Alpha Anomaly F1 Score** | **100.0%** | $\ge 87.0\%$ | PASS |
| **Beta Mitigation Fraction** | **100.0%** | 100.0% | PASS |
| **Average Repairs Needed** | **0.0** | $\le 1.0$ | PASS |
| **Mean Wall Time** | **0.22s** | $< 10.0$s | PASS |

> [!TIP]
> The automated repair loop achieved a 0-repair rate under strict validation.

---

## Suite B: Multi-Agent (Complexity-Divided) vs. Single-Agent Baseline

| Evaluation Dimension | Multi-Agent (UACP-SCL) | Single-Agent Baseline | Improvement |
| :--- | :---: | :---: | :---: |
| **Subtask Completion Rate** | **100.0%** | 75.0% | **+25.0%** |
| **Schema Pass Rate** | **100.0%** | 100.0% | Complete reliability |
| **Average Repairs** | **0.0** | 0.4 | 0 schema repairs needed |
| **Complexity Token Offload** | **33.3%** | 0.0% | **33.3% shifted to fast tier** |
| **Circuit Breaker Protection** | **Enforced (Hop 5 Halt)** | None (Unbounded risk) | Full runaway protection |
| **Authoritative Protocol Hops** | **6 hops** | 0 (monolithic) | Structured audit trail |
| **Execution Wall Time** | **0.04s** | 0.00s | Distributed pipeline |

### Key Architectural Findings:
1. **Cognitive Tier Optimization:** High-complexity subtasks route to deep-reasoning agents.
2. **Token Offloading:** **33.3%** of tokens offloaded to lightweight model.
3. **Runaway Safety:** UACP circuit breaker guarantees termination at hop 5.

---

## Suite C: Cross-Provider Portability & Protocol Overhead

### 1. Zero-Code-Change Provider Portability

| Adapter | Provider Backend | Schema Handling | Contract Verified |
| :--- | :--- | :--- | :---: |
| `FakeAdapter` | Deterministic Mock | Canonical JSON Schema | **VERIFIED** |
| `GeminiAdapter` | Google GenAI API | OpenAPI 3.0 Schema | **VERIFIED** |
| `OpenAICompatAdapter` | Groq / OpenAI | Strict JSON Schema | **VERIFIED** |
| `OllamaAdapter` | Local Ollama REST | OpenAI Compatible | **VERIFIED** |

### 2. Protocol Storage & Security Overhead

| Protocol Component | Metric | Measured Overhead | Performance Assessment |
| :--- | :--- | :---: | :--- |
| **Whiteboard 50 Writes** | Write Throughput | **10.40 ms** | High throughput ($< 1$ms per write) |
| **SHA-256 Hash Chain** | Verification Latency | **0.43 ms** | Instant state verification |
| **Tamper Detection** | State / Event Tampering | **100% Detected** | Corrupted keys immediately flagged |
| **Knowledge Store** | Contradiction Resolution | **100.0% Accuracy** | Multi-factor weighted consensus |

---

## Reproducibility & Commands

```powershell
# Offline Deterministic Benchmark (Default, fast, zero cost):
python scripts/eval.py --runs 5

# Live LLM Provider Benchmark (Requires GEMINI_API_KEY and GROQ_API_KEY):
python scripts/eval.py --live --yes --runs 3
```
