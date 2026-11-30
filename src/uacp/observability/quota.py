"""Rate-limit and quota tracking and reporting for configured LLM providers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from uacp.adapters.registry import load_models_config


class QuotaReport(BaseModel):
    """Pydantic model representing quota status and limits for a provider/alias."""

    alias: str = Field(..., description="Configured model alias (e.g. 'alpha_default').")
    provider: str = Field(..., description="Provider moniker (e.g. 'gemini', 'groq').")
    requests_used: int = Field(default=0, description="Total requests tracked in session.")
    tokens_used: int = Field(default=0, description="Total tokens consumed in session.")
    requests_per_minute_limit: int | None = Field(default=None, description="RPM free limit.")
    tokens_per_minute_limit: int | None = Field(default=None, description="TPM free limit.")
    daily_requests_limit: int | None = Field(default=None, description="Daily request limit.")
    rpm_percent: float = Field(default=0.0, description="RPM usage percentage (0-100).")
    tpm_percent: float = Field(default=0.0, description="TPM usage percentage (0-100).")
    daily_percent: float = Field(
        default=0.0, description="Daily request usage percentage (0-100)."
    )
    is_warning: bool = Field(default=False, description="True if any metric exceeds threshold.")
    warnings: list[str] = Field(default_factory=list, description="Warning descriptions.")


class QuotaReporter:
    """Tracks LLM request and token usage and compares against configured free-tier limits."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        warning_threshold: float = 0.80,
    ) -> None:
        """Initialize QuotaReporter with limits and warning threshold (default 80%)."""
        self.warning_threshold = warning_threshold
        self.models_config = load_models_config(config_path)
        self._usage: dict[str, dict[str, int]] = {}

    def record_usage(
        self,
        alias_or_provider: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        requests: int = 1,
    ) -> None:
        """Record consumed tokens and request count for an alias or provider."""
        alias = alias_or_provider
        # Resolve to known alias if provider was passed
        if alias not in self.models_config:
            for k, conf in self.models_config.items():
                if conf.provider == alias_or_provider:
                    alias = k
                    break

        if alias not in self._usage:
            self._usage[alias] = {
                "requests": 0,
                "tokens": 0,
                "input_tokens": 0,
                "output_tokens": 0,
            }

        total_tokens = input_tokens + output_tokens
        self._usage[alias]["requests"] += requests
        self._usage[alias]["tokens"] += total_tokens
        self._usage[alias]["input_tokens"] += input_tokens
        self._usage[alias]["output_tokens"] += output_tokens

    def extract_from_events(self, events: list[Any]) -> None:
        """Aggregate usage from Whiteboard audit events ('agent.llm_call' and 'trace.span')."""
        for ev in events:
            ev_type = getattr(ev, "event_type", None) or (
                ev.get("event_type") if isinstance(ev, dict) else None
            )
            raw_data = getattr(ev, "data", None) or (
                ev.get("data") if isinstance(ev, dict) else None
            )
            if not isinstance(raw_data, dict):
                continue

            if ev_type == "agent.llm_call":
                agent_id = raw_data.get("agent_id", "")
                alias = f"{agent_id}_default" if agent_id else "alpha_default"
                in_tok = int(raw_data.get("input_tokens", 0))
                out_tok = int(raw_data.get("output_tokens", 0))
                self.record_usage(alias, input_tokens=in_tok, output_tokens=out_tok, requests=1)
            elif ev_type == "trace.span" and raw_data.get("name") == "adapter.invoke":
                attrs = raw_data.get("attributes", {})
                alias = attrs.get("alias") or attrs.get("provider") or "alpha_default"
                in_tok = int(attrs.get("input_tokens", 0))
                out_tok = int(attrs.get("output_tokens", 0))
                self.record_usage(alias, input_tokens=in_tok, output_tokens=out_tok, requests=1)

    def get_report(self, alias: str) -> QuotaReport:
        """Generate a structured QuotaReport for a specific alias."""
        conf = self.models_config.get(alias)
        provider = conf.provider if conf else "unknown"
        limits = conf.limits if conf else None

        usage = self._usage.get(alias, {"requests": 0, "tokens": 0})
        req_used = usage.get("requests", 0)
        tok_used = usage.get("tokens", 0)

        rpm_limit = limits.requests_per_minute if limits else None
        tpm_limit = limits.tokens_per_minute if limits else None
        daily_limit = limits.daily_requests if limits else None

        rpm_pct = round((req_used / rpm_limit) * 100.0, 1) if rpm_limit and rpm_limit > 0 else 0.0
        tpm_pct = round((tok_used / tpm_limit) * 100.0, 1) if tpm_limit and tpm_limit > 0 else 0.0
        daily_pct = (
            round((req_used / daily_limit) * 100.0, 1) if daily_limit and daily_limit > 0 else 0.0
        )

        threshold_pct = self.warning_threshold * 100.0
        warnings: list[str] = []
        is_warn = False

        if rpm_limit and rpm_pct >= threshold_pct:
            is_warn = True
            warnings.append(
                f"Requests per minute near ceiling ({req_used}/{rpm_limit}, {rpm_pct}%)"
            )
        if tpm_limit and tpm_pct >= threshold_pct:
            is_warn = True
            warnings.append(
                f"Tokens per minute near ceiling ({tok_used}/{tpm_limit}, {tpm_pct}%)"
            )
        if daily_limit and daily_pct >= threshold_pct:
            is_warn = True
            warnings.append(
                f"Daily requests near ceiling ({req_used}/{daily_limit}, {daily_pct}%)"
            )

        return QuotaReport(
            alias=alias,
            provider=provider,
            requests_used=req_used,
            tokens_used=tok_used,
            requests_per_minute_limit=rpm_limit,
            tokens_per_minute_limit=tpm_limit,
            daily_requests_limit=daily_limit,
            rpm_percent=rpm_pct,
            tpm_percent=tpm_pct,
            daily_percent=daily_pct,
            is_warning=is_warn,
            warnings=warnings,
        )

    def get_all_reports(self) -> list[QuotaReport]:
        """Generate QuotaReports for all configured model aliases."""
        reports: list[QuotaReport] = []
        for alias in self.models_config:
            reports.append(self.get_report(alias))
        return reports

    def check_warnings(self) -> list[str]:
        """Collect all active quota threshold warnings across all aliases."""
        all_warnings: list[str] = []
        for rep in self.get_all_reports():
            all_warnings.extend(rep.warnings)
        return all_warnings
