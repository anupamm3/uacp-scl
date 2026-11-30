"""Cross-provider contract tests verifying zero-code-change portability across LLM providers.

Executes the identical SCL definition and data payload across:
1. FakeAdapter (deterministic mock)
2. GeminiAdapter (Google GenAI mock)
3. OpenAICompatAdapter (Groq/OpenAI mock via httpx.MockTransport)
4. OllamaAdapter (Local Ollama mock via httpx.MockTransport)

Asserts identical parsed JSON outputs across all four providers.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from google.genai import types as gemini_types

from uacp.adapters import (
    FakeAdapter,
    OllamaAdapter,
    OpenAICompatAdapter,
    invoke_with_repair,
)
from uacp.adapters.gemini import GeminiAdapter
from uacp.scl.ast import Output
from uacp.scl.context import RuntimeContext, bind
from uacp.scl.parser import parse

CONTRACT_SCL = """<scl version="1">
  <identity profile="contract_verifier">
    You verify audit artifacts and output standardized structured JSON.
  </identity>
  <variable name="transaction_id" source="runtime.data.transaction_id">
    Transaction to check: {{transaction_id}}
  </variable>
  <output format="json_schema" strict="true">
    {
      "type": "object",
      "required": ["status", "verified"],
      "properties": {
        "status": {"type": "string"},
        "verified": {"type": "boolean"}
      }
    }
  </output>
</scl>"""

EXPECTED_OUTPUT = {"status": "ok", "verified": True}
RAW_RESPONSE_JSON = json.dumps(EXPECTED_OUTPUT)


@pytest.mark.asyncio
async def test_cross_provider_identical_contract_execution() -> None:
    """Test identical SCL compilation and execution across 4 provider adapters."""
    # 1. Parse and bind contract SCL
    doc = parse(CONTRACT_SCL)
    ctx = RuntimeContext({"runtime": {"data": {"transaction_id": "TX-998811"}}})
    bound_doc = bind(doc, ctx)
    user_prompt = "Verify transaction integrity."
    output_node = doc.output or Output(format="json_schema", strict=True, body="")

    # 2. Setup Provider 1: FakeAdapter
    fake_adapter = FakeAdapter(script=[RAW_RESPONSE_JSON])

    # 3. Setup Provider 2: GeminiAdapter (mocked SDK client)
    gemini_mock_client = MagicMock()
    gemini_mock_generate = AsyncMock()
    gemini_mock_generate.return_value = gemini_types.GenerateContentResponse(
        candidates=[
            gemini_types.Candidate(
                content=gemini_types.Content(
                    role="model",
                    parts=[gemini_types.Part.from_text(text=RAW_RESPONSE_JSON)],
                ),
                finish_reason=gemini_types.FinishReason.STOP,
            )
        ],
        usage_metadata=gemini_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=20,
            candidates_token_count=10,
        ),
    )
    gemini_mock_client.aio.models.generate_content = gemini_mock_generate
    gemini_adapter = GeminiAdapter(client=gemini_mock_client, model_id="gemini-2.0-flash")

    # 4. Setup Provider 3: OpenAICompatAdapter (mocked transport)
    def openai_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 1234567890,
                "model": "openai/gpt-oss-20b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": RAW_RESPONSE_JSON},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )

    openai_client = httpx.AsyncClient(transport=httpx.MockTransport(openai_handler))
    openai_adapter = OpenAICompatAdapter(
        name="groq",
        model_id="openai/gpt-oss-20b",
        api_key="mock-groq-key",
        http_client=openai_client,
    )

    # 5. Setup Provider 4: OllamaAdapter (mocked local transport)
    def ollama_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "ollama-mock",
                "object": "chat.completion",
                "created": 1234567890,
                "model": "llama3.2",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": RAW_RESPONSE_JSON},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )

    ollama_client = httpx.AsyncClient(transport=httpx.MockTransport(ollama_handler))
    ollama_adapter = OllamaAdapter(
        model_id="llama3.2",
        http_client=ollama_client,
    )

    # 6. Execute identical compilation and invoke_with_repair across all 4 adapters
    adapters = [
        ("fake", fake_adapter),
        ("gemini", gemini_adapter),
        ("openai_compat", openai_adapter),
        ("ollama", ollama_adapter),
    ]

    results: dict[str, Any] = {}
    for provider_name, adapter in adapters:
        compiled_req = adapter.compile(bound_doc, user_prompt)
        assert compiled_req is not None
        assert len(compiled_req.messages) >= 1

        exec_res = await invoke_with_repair(adapter, compiled_req, output_node)
        assert exec_res is not None
        assert exec_res == EXPECTED_OUTPUT
        results[provider_name] = exec_res

    # 7. Assert semantic equality across all 4 providers
    assert results["fake"] == EXPECTED_OUTPUT
    assert results["gemini"] == EXPECTED_OUTPUT
    assert results["openai_compat"] == EXPECTED_OUTPUT
    assert results["ollama"] == EXPECTED_OUTPUT
    assert results["fake"] == results["gemini"] == results["openai_compat"] == results["ollama"]
