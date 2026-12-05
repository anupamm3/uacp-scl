# UACP-SCL Benchmark Summary: Single-Agent vs Multi-Agent

- **Timestamp (UTC):** 2026-12-05T19:27:40.746846+00:00
- **Single-Agent Alias:** `alpha_default` (groq: `openai/gpt-oss-120b`)
- **Multi-Agent Planner Alias:** `beta_default` (groq: `openai/gpt-oss-20b`)
- **Multi-Agent Alpha Alias:** `alpha_default` (groq: `openai/gpt-oss-120b`)
- **Multi-Agent Beta Alias:** `beta_default` (groq: `openai/gpt-oss-20b`)
- **Repeats per size:** 3
- **Stopped early (--max-calls):** False

## Verdict

- **Overall:** multi-agent: +142.9% total tokens, -19.6% strong-model tokens, +26.8% estimated cost, 69.1% fast-model offload, +36.8 points F1 (+12.9 points completed), -25.0 points fix_rate (-33.8 points completed), 578.6% slower [completed runs for tokens/cost/time: SA 5/9, MA 4/9]
- **Better on:** strong_model_tokens (-19.6% fewer), fast_model_offload_pct (69.1% vs 0.0%), F1 (+36.8 points higher)
- **Worse on:** total_tokens (+142.9% more), estimated_cost_usd (+26.8% higher), active_time_s (578.6% slower), fix_rate (-25.0 points lower), schema_ok (44.4% vs 55.6%)
- **Size `small`:** multi-agent: +146.3% total tokens, -38.5% strong-model tokens, +19.1% estimated cost, 75.1% fast-model offload, +16.7 points F1, -8.3 points fix_rate, 537.6% slower
- **Size `medium`:** N/A token/cost/latency comparison — incomplete due to provider rate limits/errors (SA 2/3 completed, MA 0/3 completed).
- **Size `large`:** N/A token/cost/latency comparison — incomplete due to provider rate limits/errors (SA 0/3 completed, MA 1/3 completed).

## Size: `small`

_Time, token, cost, offload, and call metrics aggregate completed runs (`schema_ok == True`) only; Schema Valid Rate, Detection F1, Fix Rate, and Failures cover all attempted runs._

| Metric | Single-Agent (mean, min to max) | Multi-Agent (mean, min to max) |
| :--- | :---: | :---: |
| Active Time (s) | 8.232s (7.662 to 8.647) | 52.485s (29.827 to 64.244) |
| Wall Time (s) | 8.232s (7.662 to 8.648) | 52.485s (29.827 to 64.244) |
| Waited / Throttled (s) | 0.000s (0.000 to 0.000) | 0.000s (0.000 to 0.000) |
| Input Tokens | 2,045.0 (2,043 to 2,046) | 6,557.3 (6,530 to 6,601) |
| Output Tokens | 3,244.0 (3,017 to 3,521) | 6,469.0 (6,049 to 7,276) |
| Total Tokens | 5,289.0 (5,063 to 5,564) | 13,026.3 (12,623 to 13,806) |
| Strong-Model Tokens | 5,289.0 (5,063 to 5,564) | 3,253.0 (2,863 to 3,896) |
| Strong-Model Calls | 1.0 (1 to 1) | 1.0 (1 to 1) |
| Estimated Cost (USD / 1k runs) | $2.978 ($2.817 to $3.174) | $3.546 ($3.263 to $4.050) |
| Fast-Model Offload (%) | 0.0% (0.0% to 0.0%) | 75.1% (71.8% to 77.4%) |
| Total LLM Calls | 1.0 (1 to 1) | 4.0 (4 to 4) |
| Repair Attempts | 0.0 (0 to 0) | 1.0 (1 to 1) |
| Detection Precision | 0.583 (0.500 to 0.750) | 0.750 (0.750 to 0.750) |
| Detection Recall | 0.583 (0.500 to 0.750) | 0.750 (0.750 to 0.750) |
| Detection F1 | 0.583 (0.500 to 0.750) | 0.750 (0.750 to 0.750) |
| Fix Rate | 0.833 (0.750 to 1.000) | 0.750 (0.500 to 1.000) |
| Protocol Hops (MA only) | N/A | 5.0 (5 to 5) |
| Subtasks (MA only) | N/A | 2.0 (2 to 2) |
| Schema Valid Rate | 100.0% (3/3) | 100.0% (3/3) |
| Failures / Errors | 0 (none) | 2 (Verification incomplete: 2 baseline anomalies remain.; Verification incomplete: 1 baseline anomalies remain.) |

## Size: `medium`

_Time, token, cost, offload, and call metrics aggregate completed runs (`schema_ok == True`) only; Schema Valid Rate, Detection F1, Fix Rate, and Failures cover all attempted runs._

| Metric | Single-Agent (mean, min to max) | Multi-Agent (mean, min to max) |
| :--- | :---: | :---: |
| Active Time (s) | 8.711s (8.392 to 9.031) | N/A (0/3 completed) |
| Wall Time (s) | 8.711s (8.392 to 9.031) | N/A (0/3 completed) |
| Waited / Throttled (s) | 0.000s (0.000 to 0.000) | N/A (0/3 completed) |
| Input Tokens | 3,551.0 (3,549 to 3,553) | N/A (0/3 completed) |
| Output Tokens | 3,732.5 (3,592 to 3,873) | N/A (0/3 completed) |
| Total Tokens | 7,283.5 (7,145 to 7,422) | N/A (0/3 completed) |
| Strong-Model Tokens | 7,283.5 (7,145 to 7,422) | N/A (0/3 completed) |
| Strong-Model Calls | 1.0 (1 to 1) | N/A (0/3 completed) |
| Estimated Cost (USD / 1k runs) | $3.822 ($3.723 to $3.921) | N/A (0/3 completed) |
| Fast-Model Offload (%) | 0.0% (0.0% to 0.0%) | N/A (0/3 completed) |
| Total LLM Calls | 1.0 (1 to 1) | N/A (0/3 completed) |
| Repair Attempts | 0.0 (0 to 0) | N/A (0/3 completed) |
| Detection Precision | 0.417 (0.000 to 0.750) | 0.690 (0.500 to 1.000) |
| Detection Recall | 0.417 (0.000 to 0.750) | 0.833 (0.500 to 1.000) |
| Detection F1 | 0.417 (0.000 to 0.750) (completed: 0.625) | 0.742 (0.500 to 1.000) (completed: N/A 0/3) |
| Fix Rate | 0.667 (0.000 to 1.000) (completed: 1.000) | 0.000 (0.000 to 0.000) (completed: N/A 0/3) |
| Protocol Hops (MA only) | N/A | N/A (0/3 completed) |
| Subtasks (MA only) | N/A | N/A (0/3 completed) |
| Schema Valid Rate | 66.7% (2/3) | 0.0% (0/3) |
| Failures / Errors | 1 (context_limit) | 3 (RuntimeError: Router error (-32603): Internal handler error in agent 'beta': Generation stopped due to max token limit; RuntimeError: Router error (-32603): Internal handler error in agent 'beta': groq API error (413): Error code: 413 - {'error': {'message': 'Request too large for model `openai/gpt-oss-20b` in organization `org_01kw48tb5yf1bszewqv687e8ck` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 9044, please reduce your message size and try again. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}; RuntimeError: Router error (-32603): Internal handler error in agent 'beta': groq API error (413): Error code: 413 - {'error': {'message': 'Request too large for model `openai/gpt-oss-20b` in organization `org_01kw48tb5yf1bszewqv687e8ck` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 9982, please reduce your message size and try again. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}) |

## Size: `large`

_Time, token, cost, offload, and call metrics aggregate completed runs (`schema_ok == True`) only; Schema Valid Rate, Detection F1, Fix Rate, and Failures cover all attempted runs._

| Metric | Single-Agent (mean, min to max) | Multi-Agent (mean, min to max) |
| :--- | :---: | :---: |
| Active Time (s) | N/A (0/3 completed) | 71.187s (71.187 to 71.187) |
| Wall Time (s) | N/A (0/3 completed) | 71.187s (71.187 to 71.187) |
| Waited / Throttled (s) | N/A (0/3 completed) | 0.000s (0.000 to 0.000) |
| Input Tokens | N/A (0/3 completed) | 12,999.0 (12,999 to 12,999) |
| Output Tokens | N/A (0/3 completed) | 7,051.0 (7,051 to 7,051) |
| Total Tokens | N/A (0/3 completed) | 20,050.0 (20,050 to 20,050) |
| Strong-Model Tokens | N/A (0/3 completed) | 9,813.0 (9,813 to 9,813) |
| Strong-Model Calls | N/A (0/3 completed) | 3.0 (3 to 3) |
| Estimated Cost (USD / 1k runs) | N/A (0/3 completed) | $6.174 ($6.174 to $6.174) |
| Fast-Model Offload (%) | N/A (0/3 completed) | 51.1% (51.1% to 51.1%) |
| Total LLM Calls | N/A (0/3 completed) | 6.0 (6 to 6) |
| Repair Attempts | N/A (0/3 completed) | 1.0 (1 to 1) |
| Detection Precision | 0.000 (0.000 to 0.000) | 0.567 (0.500 to 0.600) |
| Detection Recall | 0.000 (0.000 to 0.000) | 0.667 (0.500 to 0.750) |
| Detection F1 | 0.000 (0.000 to 0.000) (completed: N/A 0/3) | 0.611 (0.500 to 0.667) (completed: 0.667) |
| Fix Rate | 0.000 (0.000 to 0.000) (completed: N/A 0/3) | 0.000 (0.000 to 0.000) (completed: 0.000) |
| Protocol Hops (MA only) | N/A (0/3 completed) | 5.0 (5 to 5) |
| Subtasks (MA only) | N/A (0/3 completed) | 2.0 (2 to 2) |
| Schema Valid Rate | 0.0% (0/3) | 33.3% (1/3) |
| Failures / Errors | 3 (context_limit; context_limit; context_limit) | 3 (RuntimeError: Router error (-32603): Internal handler error in agent 'beta': groq API error (413): Error code: 413 - {'error': {'message': 'Request too large for model `openai/gpt-oss-20b` in organization `org_01kw48tb5yf1bszewqv687e8ck` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 8803, please reduce your message size and try again. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}; Repair invocation failed: groq API error (413): Error code: 413 - {'error': {'message': 'Request too large for model `openai/gpt-oss-20b` in organization `org_01kw48tb5yf1bszewqv687e8ck` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 8469, please reduce your message size and try again. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}; RuntimeError: Router error (-32603): Internal handler error in agent 'beta': groq API error (413): Error code: 413 - {'error': {'message': 'Request too large for model `openai/gpt-oss-20b` in organization `org_01kw48tb5yf1bszewqv687e8ck` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 9524, please reduce your message size and try again. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}) |

## Charts

- `results/charts/active_time_s.png`
- `results/charts/total_tokens.png`
- `results/charts/strong_model_tokens.png`
- `results/charts/estimated_cost_usd.png`
- `results/charts/f1.png`
- `results/charts/fix_rate.png`
