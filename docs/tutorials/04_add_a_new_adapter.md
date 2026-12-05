# Tutorial 4: Add a New Adapter

Adapters bridge provider-neutral SCL contracts and UACP workflows to specific LLM SDKs or HTTP APIs. By rule, all provider SDK imports live exclusively inside `src/uacp/adapters/`.

In this tutorial, you will learn how to implement, register, and contract-test a new provider adapter.

---

## 1. The `Adapter` Interface

Every adapter inherits from `Adapter` (`src/uacp/adapters/base.py`) and defines:

1. Attributes:
   - `name: str` — Provider moniker (e.g. `"custom_cloud"`).
   - `capabilities: AdapterCapabilities` — Flags (`supports_native_schema`, `supports_system_role`, `max_context`).
2. Methods:
   - `compile(bound_doc: BoundDocument, user_message: str | Message) -> CompiledRequest`: Maps SCL nodes (`<identity>`, `<example>`, `<variable>`, `<output>`) into a canonical `CompiledRequest`.
   - `async def invoke(request: CompiledRequest) -> LLMResult`: Executes the request with `QuotaGuard`, timeouts, retries (`with_retry`), and exception mapping (`RateLimited`, `AuthError`, `ModelRefusal`, `TruncatedOutput`).

Shared helpers in `uacp.adapters.base` (`build_identity_system`, `render_examples`, `build_data_blocks`) prevent duplicating SCL assembly code across adapters.

---

## 2. Implementing a Custom Adapter

```python
from __future__ import annotations

from typing import Any

import httpx

from uacp.adapters.base import (
    Adapter,
    AdapterCapabilities,
    AuthError,
    CompiledRequest,
    LLMResult,
    Message,
    ProviderError,
    RateLimited,
    Usage,
    build_data_blocks,
    build_identity_system,
    render_examples,
)
from uacp.adapters.registry import QuotaGuard
from uacp.adapters.schema_tools import normalize_schema_for
from uacp.scl.context import BoundDocument


class CustomCloudAdapter(Adapter):
    """Adapter for an OpenAI-style CustomCloud HTTP endpoint."""

    name: str = "custom_cloud"

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.customcloud.example/v1",
        model_id: str = "custom-model-v1",
        quota_guard: QuotaGuard | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model_id = model_id
        self.quota_guard = quota_guard or QuotaGuard()
        self._http_client = http_client
        self.capabilities = AdapterCapabilities(
            supports_native_schema=True,
            supports_system_role=True,
            max_context=128_000,
        )

    def compile(self, bound_doc: BoundDocument, user_message: str | Message) -> CompiledRequest:
        sys_text = build_identity_system(bound_doc)
        messages: list[Message] = [Message(role="system", content=sys_text)]

        # Map <example> pairs into alternating user/assistant turns
        for ex_in, ex_out in render_examples(bound_doc):
            messages.append(Message(role="user", content=ex_in))
            messages.append(Message(role="assistant", content=ex_out))

        # Combine escaped <variable> blocks with user message
        data_blocks = build_data_blocks(bound_doc)
        user_text = user_message.content if isinstance(user_message, Message) else user_message
        combined_user = f"{data_blocks}\n\n{user_text}".strip() if data_blocks else user_text
        messages.append(Message(role="user", content=combined_user))

        # Normalize Draft-07 schema for strict JSON output
        response_schema: dict[str, Any] | None = None
        output_mode = "prompt_only"
        doc_out = bound_doc.document.output
        if doc_out and doc_out.format == "json_schema" and doc_out.schema:
            response_schema = normalize_schema_for("openai_strict", doc_out.schema)
            output_mode = "native_schema"

        return CompiledRequest(
            provider=self.name,
            model=self.model_id,
            messages=messages,
            system=sys_text,
            response_schema=response_schema,
            output_mode=output_mode,  # type: ignore[arg-type]
        )

    async def invoke(self, request: CompiledRequest) -> LLMResult:
        await self.quota_guard.acquire()

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
        }
        if request.response_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": request.response_schema, "strict": True},
            }

        headers = {"Authorization": f"Bearer {self.api_key}"}

        async def _post(client: httpx.AsyncClient) -> LLMResult:
            try:
                resp = await client.post(
                    f"{self.base_url.rstrip('/')}/chat/completions",
                    json=payload,
                    headers=headers,
                )
            except httpx.TimeoutException as exc:
                raise TimeoutError("CustomCloud request timed out") from exc

            if resp.status_code == 429:
                retry_after = float(resp.headers.get("retry-after", "1.0"))
                raise RateLimited("Rate limit exceeded", retry_after=retry_after, provider=self.name)
            if resp.status_code in (401, 403):
                raise AuthError(f"Authentication failed: {resp.status_code}", provider=self.name)
            if resp.status_code >= 400:
                raise ProviderError(f"Provider error {resp.status_code}", provider=self.name)

            body = resp.json()
            text = body["choices"][0]["message"]["content"]
            raw_usage = body.get("usage", {})
            return LLMResult(
                text=text,
                usage=Usage(
                    input_tokens=int(raw_usage.get("prompt_tokens", 0)),
                    output_tokens=int(raw_usage.get("completion_tokens", 0)),
                    requests=1,
                ),
            )

        if self._http_client is not None:
            return await _post(self._http_client)
        async with httpx.AsyncClient(timeout=30.0) as client:
            return await _post(client)
```

---

## 3. Registering the Adapter & Configuring Aliases

Register your adapter class cleanly in the registry:

```python
from uacp.adapters.registry import register_adapter

register_adapter("custom_cloud", CustomCloudAdapter)
```

Define the provider and alias in `config/models.yaml` (never hardcode API keys or model IDs in source files):

```yaml
providers:
  custom_cloud:
    base_url: "https://api.customcloud.example/v1"
    api_key_env: "CUSTOM_CLOUD_API_KEY"
    capabilities:
      supports_native_schema: true
      supports_system_role: true
      max_context: 128000

aliases:
  custom_default:
    provider: custom_cloud
    model_id: "PLACEHOLDER_CUSTOM_MODEL"
    limits:
      requests_per_minute: 60
      daily_requests: 5000
```

---

## 4. Contract Testing with `httpx.MockTransport`

Per project rules, tests must never make live external network calls. Inject `httpx.AsyncClient(transport=httpx.MockTransport(...))` to verify schema compliance and `invoke_with_repair`:

```python
import json
import httpx
import pytest

from uacp.adapters.enforcer import invoke_with_repair
from uacp.scl.ast import Output
from uacp.scl.context import RuntimeContext, bind
from uacp.scl.parser import parse


@pytest.mark.asyncio
async def test_custom_cloud_contract() -> None:
    expected = {
        "subtask_id": "subtask-1",
        "status": "completed",
        "output": "Done",
        "confidence": 0.99,
        "notes": "Verified",
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(expected)}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 25},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as mock_client:
        adapter = CustomCloudAdapter(api_key="test-mock-key", http_client=mock_client)
        doc = parse(open("examples/task_worker.scl", encoding="utf-8").read())
        bound = bind(doc, RuntimeContext({"data": {"subtask": {}, "dependency_outputs": {}}}))
        compiled = adapter.compile(bound, "Execute task")
        output_node = doc.output or Output(format="json_schema", strict=True, body="")
        parsed = await invoke_with_repair(adapter, compiled, output_node)
        assert parsed == expected
```
