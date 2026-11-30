"""Ollama (local) adapter using OpenAI-compatible local endpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from uacp.adapters.base import AdapterCapabilities
from uacp.adapters.openai_compat_adapter import OpenAICompatAdapter
from uacp.adapters.registry import QuotaGuard


class OllamaAdapter(OpenAICompatAdapter):
    """Adapter for Ollama local models via OpenAI-compatible REST endpoint."""

    def __init__(
        self,
        model_id: str | None = None,
        base_url: str = "http://localhost:11434/v1",
        api_key_env: str | None = None,
        api_key: str | None = "ollama-local",
        client: Any = None,
        http_client: httpx.AsyncClient | None = None,
        quota_guard: QuotaGuard | None = None,
        timeout: float = 60.0,
        temperature: float = 0.0,
        capabilities: AdapterCapabilities | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        super().__init__(
            name="ollama",
            model_id=model_id,
            base_url=base_url,
            api_key_env=api_key_env,
            api_key=api_key,
            client=client,
            http_client=http_client,
            quota_guard=quota_guard,
            timeout=timeout,
            temperature=temperature,
            capabilities=capabilities,
            config_path=config_path,
        )
