# UACP-SCL Benchmark Summary: Single-Agent vs Multi-Agent

- **Timestamp (UTC):** 2026-12-05T13:55:54.990417+00:00
- **Single-Agent Alias:** `alpha_default` (gemini: `gemini-3.8-flash`)
- **Multi-Agent Planner Alias:** `beta_default` (groq: `openai/gpt-oss-20b`)
- **Multi-Agent Alpha Alias:** `alpha_default` (gemini: `gemini-3.8-flash`)
- **Multi-Agent Beta Alias:** `beta_default` (groq: `openai/gpt-oss-20b`)
- **Repeats per size:** 3
- **Stopped early (--max-calls):** False

## Verdict

- **Overall:** multi-agent: +63.7% total tokens, -29.7% strong-model tokens, -39.6% estimated cost, 57.0% fast-model offload, +11.1 points F1 (+25.0 points completed), +13.9 points fix_rate (+25.0 points completed), 351.3% slower [completed runs for tokens/cost/time: SA 1/9, MA 2/9]
- **Better on:** strong_model_tokens (-29.7% fewer), estimated_cost_usd (-39.6% lower), fast_model_offload_pct (57.0% vs 0.0%), F1 (+11.1 points higher), fix_rate (+13.9 points higher), schema_ok (22.2% vs 11.1%)
- **Worse on:** total_tokens (+63.7% more), active_time_s (351.3% slower)
- **Size `small`:** multi-agent: +63.7% total tokens, -29.7% strong-model tokens, -39.6% estimated cost, 57.0% fast-model offload, +33.3 points F1 (+25.0 points completed), +41.7 points fix_rate (+25.0 points completed), 351.3% slower — *incomplete due to provider rate limits/errors (SA 1/3 completed, MA 2/3 completed)*
- **Size `medium`:** N/A token/cost/latency comparison — incomplete due to provider rate limits/errors (SA 0/3 completed, MA 0/3 completed).
- **Size `large`:** N/A token/cost/latency comparison — incomplete due to provider rate limits/errors (SA 0/3 completed, MA 0/3 completed).

## Size: `small`

_Time, token, cost, offload, and call metrics aggregate completed runs (`schema_ok == True`) only; Schema Valid Rate, Detection F1, Fix Rate, and Failures cover all attempted runs._

| Metric | Single-Agent (mean, min to max) | Multi-Agent (mean, min to max) |
| :--- | :---: | :---: |
| Active Time (s) | 40.351s (40.351 to 40.351) | 182.112s (116.340 to 247.885) |
| Wall Time (s) | 40.351s (40.351 to 40.351) | 182.112s (116.340 to 247.885) |
| Waited / Throttled (s) | 0.000s (0.000 to 0.000) | 0.000s (0.000 to 0.000) |
| Input Tokens | 2,027.0 (2,027 to 2,027) | 3,816.0 (3,809 to 3,823) |
| Output Tokens | 1,765.0 (1,765 to 1,765) | 2,391.0 (2,242 to 2,540) |
| Total Tokens | 3,792.0 (3,792 to 3,792) | 6,207.0 (6,065 to 6,349) |
| Strong-Model Tokens | 3,792.0 (3,792 to 3,792) | 2,665.0 (2,641 to 2,689) |
| Strong-Model Calls | 1.0 (1 to 1) | 2.0 (2 to 2) |
| Estimated Cost (USD / 1k runs) | $8.139 ($8.139 to $8.139) | $4.913 ($4.881 to $4.944) |
| Fast-Model Offload (%) | 0.0% (0.0% to 0.0%) | 57.0% (55.7% to 58.4%) |
| Total LLM Calls | 1.0 (1 to 1) | 3.0 (3 to 3) |
| Repair Attempts | 0.0 (0 to 0) | 0.0 (0 to 0) |
| Detection Precision | 0.167 (0.000 to 0.500) | 0.500 (0.000 to 0.750) |
| Detection Recall | 0.167 (0.000 to 0.500) | 0.500 (0.000 to 0.750) |
| Detection F1 | 0.167 (0.000 to 0.500) (completed: 0.500) | 0.500 (0.000 to 0.750) (completed: 0.750) |
| Fix Rate | 0.250 (0.000 to 0.750) (completed: 0.750) | 0.667 (0.000 to 1.000) (completed: 1.000) |
| Protocol Hops (MA only) | N/A | 5.0 (5 to 5) |
| Subtasks (MA only) | N/A | 2.0 (2 to 2) |
| Schema Valid Rate | 33.3% (1/3) | 66.7% (2/3) |
| Failures / Errors | 2 (ProviderError: Gemini API error (503): This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.; rate_limited) | 1 (rate_limited) |

## Size: `medium`

_Time, token, cost, offload, and call metrics aggregate completed runs (`schema_ok == True`) only; Schema Valid Rate, Detection F1, Fix Rate, and Failures cover all attempted runs._

| Metric | Single-Agent (mean, min to max) | Multi-Agent (mean, min to max) |
| :--- | :---: | :---: |
| Active Time (s) | N/A (0/3 completed) | N/A (0/3 completed) |
| Wall Time (s) | N/A (0/3 completed) | N/A (0/3 completed) |
| Waited / Throttled (s) | N/A (0/3 completed) | N/A (0/3 completed) |
| Input Tokens | N/A (0/3 completed) | N/A (0/3 completed) |
| Output Tokens | N/A (0/3 completed) | N/A (0/3 completed) |
| Total Tokens | N/A (0/3 completed) | N/A (0/3 completed) |
| Strong-Model Tokens | N/A (0/3 completed) | N/A (0/3 completed) |
| Strong-Model Calls | N/A (0/3 completed) | N/A (0/3 completed) |
| Estimated Cost (USD / 1k runs) | N/A (0/3 completed) | N/A (0/3 completed) |
| Fast-Model Offload (%) | N/A (0/3 completed) | N/A (0/3 completed) |
| Total LLM Calls | N/A (0/3 completed) | N/A (0/3 completed) |
| Repair Attempts | N/A (0/3 completed) | N/A (0/3 completed) |
| Detection Precision | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) |
| Detection Recall | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) |
| Detection F1 | 0.000 (0.000 to 0.000) (completed: N/A 0/3) | 0.000 (0.000 to 0.000) (completed: N/A 0/3) |
| Fix Rate | 0.000 (0.000 to 0.000) (completed: N/A 0/3) | 0.000 (0.000 to 0.000) (completed: N/A 0/3) |
| Protocol Hops (MA only) | N/A (0/3 completed) | N/A (0/3 completed) |
| Subtasks (MA only) | N/A (0/3 completed) | N/A (0/3 completed) |
| Schema Valid Rate | 0.0% (0/3) | 0.0% (0/3) |
| Failures / Errors | 3 (rate_limited; rate_limited; rate_limited) | 3 (rate_limited; rate_limited; rate_limited) |

## Size: `large`

_Time, token, cost, offload, and call metrics aggregate completed runs (`schema_ok == True`) only; Schema Valid Rate, Detection F1, Fix Rate, and Failures cover all attempted runs._

| Metric | Single-Agent (mean, min to max) | Multi-Agent (mean, min to max) |
| :--- | :---: | :---: |
| Active Time (s) | N/A (0/3 completed) | N/A (0/3 completed) |
| Wall Time (s) | N/A (0/3 completed) | N/A (0/3 completed) |
| Waited / Throttled (s) | N/A (0/3 completed) | N/A (0/3 completed) |
| Input Tokens | N/A (0/3 completed) | N/A (0/3 completed) |
| Output Tokens | N/A (0/3 completed) | N/A (0/3 completed) |
| Total Tokens | N/A (0/3 completed) | N/A (0/3 completed) |
| Strong-Model Tokens | N/A (0/3 completed) | N/A (0/3 completed) |
| Strong-Model Calls | N/A (0/3 completed) | N/A (0/3 completed) |
| Estimated Cost (USD / 1k runs) | N/A (0/3 completed) | N/A (0/3 completed) |
| Fast-Model Offload (%) | N/A (0/3 completed) | N/A (0/3 completed) |
| Total LLM Calls | N/A (0/3 completed) | N/A (0/3 completed) |
| Repair Attempts | N/A (0/3 completed) | N/A (0/3 completed) |
| Detection Precision | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) |
| Detection Recall | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) |
| Detection F1 | 0.000 (0.000 to 0.000) (completed: N/A 0/3) | 0.000 (0.000 to 0.000) (completed: N/A 0/3) |
| Fix Rate | 0.000 (0.000 to 0.000) (completed: N/A 0/3) | 0.000 (0.000 to 0.000) (completed: N/A 0/3) |
| Protocol Hops (MA only) | N/A (0/3 completed) | N/A (0/3 completed) |
| Subtasks (MA only) | N/A (0/3 completed) | N/A (0/3 completed) |
| Schema Valid Rate | 0.0% (0/3) | 0.0% (0/3) |
| Failures / Errors | 3 (rate_limited; rate_limited; rate_limited) | 3 (rate_limited; rate_limited; rate_limited) |

## Charts

- `results/charts/active_time_s.png`
- `results/charts/total_tokens.png`
- `results/charts/strong_model_tokens.png`
- `results/charts/estimated_cost_usd.png`
- `results/charts/f1.png`
- `results/charts/fix_rate.png`
