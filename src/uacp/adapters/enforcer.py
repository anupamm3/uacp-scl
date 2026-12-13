"""Output contract validation and repair enforcer for LLM adapters."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol, cast, runtime_checkable

from jsonschema import Draft7Validator  # type: ignore[import-untyped]

from uacp.adapters.base import Adapter, LLMResult, Message
from uacp.adapters.schema_tools import extract_json
from uacp.observability.tracing import span
from uacp.scl.ast import Output


class OutputViolation(Exception):  # noqa: N818
    """Raised when LLM output violates the required SCL output contract."""

    def __init__(self, errors: list[str], *, raw_text: str | None = None) -> None:
        cleaned_errors = [
            re.sub(r"^(?:OutputViolation:\s*)+", "", err.strip())
            for err in errors
            if isinstance(err, str) and err.strip()
        ]
        self.errors = cleaned_errors or list(errors)
        self.raw_text = raw_text
        summary = "; ".join(self.errors) if self.errors else "Output contract violation"
        super().__init__(summary)

    def __str__(self) -> str:
        return "; ".join(self.errors) if self.errors else "Output contract violation"


@runtime_checkable
class LLMAdapter(Protocol):
    """Protocol for LLM adapter invocations."""

    async def invoke(self, request: Any) -> LLMResult:
        """Invoke the LLM with a request payload."""
        ...


__all__ = [
    "Adapter",
    "LLMAdapter",
    "LLMResult",
    "OutputViolation",
    "enforce",
    "invoke_with_repair",
]


def enforce(output_node: Output, raw: str) -> dict[str, Any] | list[Any] | str:
    """Validate raw model output against an SCL Output specification.

    Args:
        output_node: SCL Output AST node containing format, strict, and schema.
        raw: Raw textual output returned by an LLM.

    Returns:
        Parsed JSON dictionary/list for 'json_schema' format, or string for 'markdown'.

    Raises:
        OutputViolation: If the output does not conform to the schema or constraints.
    """
    if output_node.format == "json_schema":
        # Determine target schema from AST node first so extraction respects root type
        schema = output_node.schema
        if schema is None and output_node.body.strip():
            try:
                schema = json.loads(output_node.body)
            except json.JSONDecodeError as exc:
                raise OutputViolation(
                    [f"Invalid schema in output node: {exc}"],
                    raw_text=raw,
                ) from exc

        try:
            parsed = extract_json(raw, schema=schema)
        except ValueError as exc:
            raise OutputViolation([f"JSON extraction failed: {exc}"], raw_text=raw) from exc

        if schema is not None:
            validator = Draft7Validator(schema)
            validation_errors = [
                f"{err.json_path or 'root'}: {err.message}"
                for err in validator.iter_errors(parsed)
            ]
            if validation_errors:
                raise OutputViolation(validation_errors, raw_text=raw)

        return cast(dict[str, Any] | list[Any], parsed)

    if output_node.format == "markdown":
        if output_node.strict and not raw.strip():
            raise OutputViolation(["Output cannot be empty"], raw_text=raw)
        return raw

    raise OutputViolation([f"Unsupported output format: {output_node.format}"], raw_text=raw)


def _append_repair_messages(
    request: Any,
    bad_answer: str,
    error_messages: list[str],
    *,
    output_node: Output | None = None,
) -> None:
    """Append bad response and corrective message to request message history."""
    errors_formatted = "\n".join(f"- {e}" for e in error_messages)
    expected_root = "object"
    if output_node is not None and isinstance(output_node.schema, dict):
        schema_type = output_node.schema.get("type")
        if schema_type == "array":
            expected_root = "array"

    if expected_root == "array":
        format_guidance = (
            "Please output ONLY a single valid JSON array as the corrected JSON matching "
            "the required schema, without markdown prose or commentary."
        )
    else:
        format_guidance = (
            "Please output ONLY a single valid JSON object as the corrected JSON matching "
            "the required schema, without surrounding markdown prose or commentary. "
            "Place any Python code or multi-line analysis inside the target JSON string field "
            'with valid JSON escaping (\\n, \\").'
        )

    corrective_text = (
        f"Your previous response violated the required schema:\n{errors_formatted}\n"
        f"{format_guidance}"
    )

    if hasattr(request, "messages") and isinstance(request.messages, list):
        use_message_model = any(isinstance(m, Message) for m in request.messages) or hasattr(
            request, "output_mode"
        )
        if use_message_model:
            request.messages.append(Message(role="assistant", content=bad_answer))
            request.messages.append(Message(role="user", content=corrective_text))
        else:
            request.messages.append({"role": "assistant", "content": bad_answer})
            request.messages.append({"role": "user", "content": corrective_text})
    elif (
        isinstance(request, dict)
        and "messages" in request
        and isinstance(request["messages"], list)
    ):
        request["messages"].append({"role": "assistant", "content": bad_answer})
        request["messages"].append({"role": "user", "content": corrective_text})
    elif isinstance(request, list):
        request.append({"role": "assistant", "content": bad_answer})
        request.append({"role": "user", "content": corrective_text})


async def invoke_with_repair(
    adapter: Adapter | LLMAdapter,
    request: Any,
    output_node: Output,
    max_repairs: int = 2,
) -> dict[str, Any] | list[Any] | str:
    """Invoke adapter and automatically attempt corrective repairs on output contract violations.

    Args:
        adapter: LLM adapter adhering to LLMAdapter protocol.
        request: Request payload (e.g. object or dict with 'messages' list).
        output_node: Expected output contract.
        max_repairs: Maximum number of corrective repair attempts before raising.

    Returns:
        Enforced output (parsed dict/list or string).

    Raises:
        OutputViolation: When output fails enforcement after max_repairs attempts.
    """
    repairs_attempted = 0

    while True:
        async with span("adapter.invoke", attempt=repairs_attempted) as s:
            result = await adapter.invoke(request)
            if hasattr(result, "usage") and result.usage:
                s.set_attribute("input_tokens", getattr(result.usage, "input_tokens", 0))
                s.set_attribute("output_tokens", getattr(result.usage, "output_tokens", 0))
                s.set_attribute("total_tokens", getattr(result.usage, "total_tokens", 0))
            if hasattr(result, "model_id"):
                s.set_attribute("model", result.model_id)

        raw_content = getattr(result, "content", None)
        raw_text: str = raw_content if isinstance(raw_content, str) else str(result)

        try:
            return enforce(output_node, raw_text)
        except OutputViolation as violation:
            if violation.raw_text is None:
                violation.raw_text = raw_text
            if repairs_attempted >= max_repairs:
                raise violation

            repairs_attempted += 1
            with span(
                "enforcer.repair",
                attempt=repairs_attempted,
                errors=violation.errors,
            ):
                _append_repair_messages(
                    request,
                    raw_text,
                    violation.errors,
                    output_node=output_node,
                )
